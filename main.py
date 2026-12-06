import bisect
import glob
import json
import math
import os

CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


def median(a):
    n = len(a)
    if n == 0:
        return 0.0
    if n == 1:
        return a[0]
    if n == 2:
        return 0.5 * (a[0] + a[1])
    if n == 3:
        x, y, z = a[0], a[1], a[2]
        if x > y:
            x, y = y, x
        if y > z:
            y = z
        return x if x > y else y
    a = sorted(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def quantile(a, q):
    a = sorted(a)
    n = len(a)
    if n == 1:
        return a[0]
    p = q * (n - 1)
    lo = int(math.floor(p))
    hi = min(lo + 1, n - 1)
    return a[lo] + (a[hi] - a[lo]) * (p - lo)


def mad(a):
    m = median(a)
    return median([abs(x - m) for x in a])


def linfit(xs, ys):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, my, sum((y - my) ** 2 for y in ys)
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ic = my - sl * mx
    return sl, ic, sum((y - (ic + sl * x)) ** 2 for x, y in zip(xs, ys))


def qfit(xs, ys):
    nn = len(xs)
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x ** 3 for x in xs)
    s4 = sum(x ** 4 for x in xs)
    u0 = sum(ys)
    u1 = sum(x * y for x, y in zip(xs, ys))
    u2 = sum(x * x * y for x, y in zip(xs, ys))
    A = [[nn, s1, s2], [s1, s2, s3], [s2, s3, s4]]
    Bv = [u0, u1, u2]

    def det3(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))

    D = det3(A)
    if abs(D) <= 1e-9:
        return None
    sol = []
    for col in range(3):
        M = [row[:] for row in A]
        for r in range(3):
            M[r][col] = Bv[r]
        sol.append(det3(M) / D)
    a, b, c = sol
    return a, b, c, sum((y - (a + b * x + c * x * x)) ** 2 for x, y in zip(xs, ys))


def floor_split(v, t=None):
    n = len(v)
    if n < 10:
        return [True] * n
    lv = sorted(math.log(x) for x in v)
    # Top-3 gaps by (gap, index), same selection/order as a full
    # descending sort, without sorting all n-1 gap tuples.
    gaps = []
    for i in range(n - 1):
        cand = (lv[i + 1] - lv[i], i)
        if len(gaps) < 3:
            gaps.append(cand)
            gaps.sort(reverse=True)
        elif cand > gaps[-1]:
            gaps[-1] = cand
            gaps.sort(reverse=True)

    def med_sorted(a, lo, hi):
        m = hi - lo
        mid = lo + m // 2
        return a[mid] if m % 2 else 0.5 * (a[mid - 1] + a[mid])

    for gap, i in gaps:
        nlow = i + 1
        nhigh = n - nlow
        if nhigh < 8 or nlow < 2:
            continue
        med_low = med_sorted(lv, 0, i + 1)
        low_mad = median([abs(x - med_low) for x in lv[:i + 1]])
        med_gap = med_sorted(lv, i + 1, n) - med_low
        ok = med_gap >= math.log(3.5) and (
            (gap >= math.log(2.0) and low_mad <= 0.22 and nlow >= 3) or
            (gap >= math.log(4.0) and low_mad <= 0.22))
        if ok:
            thr = math.exp(0.5 * (lv[i] + lv[i + 1]))
            return [x >= thr for x in v]
    c0, c1 = quantile(lv, 0.1), quantile(lv, 0.9)
    if c1 - c0 >= 1e-9:
        lvs = lv[::n // 4000 + 1] if n > 4000 else lv
        for _ in range(40):
            s0 = s1 = n0 = n1 = 0
            for x in lvs:
                if abs(x - c0) <= abs(x - c1):
                    s0 += x
                    n0 += 1
                else:
                    s1 += x
                    n1 += 1
            if n0 == 0 or n1 == 0:
                break
            nc0, nc1 = s0 / n0, s1 / n1
            if abs(nc0 - c0) < 1e-9 and abs(nc1 - c1) < 1e-9:
                c0, c1 = nc0, nc1
                break
            c0, c1 = nc0, nc1
        if c1 - c0 >= math.log(3.2):
            low = [x for x in lv if abs(x - c0) <= abs(x - c1)]
            high = [x for x in lv if abs(x - c0) > abs(x - c1)]
            thr = 0.5 * (c0 + c1)
            band = sum(1 for x in lv if abs(x - thr) < 0.18) / n
            if (len(low) >= 3 and len(high) >= 8 and mad(low) <= 0.14
                    and band <= 0.10
                    and quantile(high, 0.10) - quantile(low, 0.90) >= math.log(1.9)):
                tval = math.exp(thr)
                mask = [x >= tval for x in v]
                if t is not None:
                    low_t = [t[i] for i in range(n) if not mask[i]]
                    high_t = [t[i] for i in range(n) if mask[i]]
                    if high_t and high_t[-1] - high_t[0] >= 14:
                        hq10 = quantile(high_t, 0.10)
                        early = sum(1 for x in low_t if x < hq10) / max(len(low_t), 1)
                        if early >= 0.9:
                            return [True] * n
                return mask
    return [True] * n


def prefix_like(t, mask):
    low_t = [t[i] for i in range(len(t)) if not mask[i]]
    high_t = [t[i] for i in range(len(t)) if mask[i]]
    if len(low_t) < 6 or len(high_t) < 7:
        return False
    if low_t[-1] - low_t[0] < 10 or high_t[-1] - high_t[0] < 14:
        return False
    late = sum(1 for x in low_t if x > quantile(high_t, 0.05))
    return late <= max(2, 0.3 * len(low_t))


def glitch_mask(lv):
    n = len(lv)
    keep = [True] * n
    for i in range(1, n - 1):
        mid = 0.5 * (lv[i - 1] + lv[i + 1])
        if abs(lv[i] - mid) > 0.85 and abs(lv[i - 1] - lv[i + 1]) < 0.45:
            keep[i] = False
    if n >= 3:
        if abs(lv[0] - 0.5 * (lv[1] + lv[2])) > 0.85 and abs(lv[1] - lv[2]) < 0.45:
            keep[0] = False
        if abs(lv[-1] - 0.5 * (lv[-2] + lv[-3])) > 0.85 and abs(lv[-2] - lv[-3]) < 0.45:
            keep[-1] = False
    for i in range(1, n - 2):
        if abs(lv[i] - lv[i + 1]) < 0.3 and abs(lv[i - 1] - lv[i + 2]) < 0.45:
            mid = 0.5 * (lv[i - 1] + lv[i + 2])
            if abs(lv[i] - mid) > 0.85 and abs(lv[i + 1] - mid) > 0.85:
                keep[i] = keep[i + 1] = False
    return keep


def transient_mask(t, lv):
    n = len(t)
    keep = [True] * n
    if n < 20:
        return keep
    for i in range(1, n):
        if t[i] - t[i - 1] < 6:
            continue
        a = bisect.bisect_left(t, t[i] + 4, i)
        b = bisect.bisect_right(t, t[i] + 20, i)
        after = lv[a:b]
        if len(after) < 2:
            continue
        base = median(after)
        j = i
        while j < n and t[j] - t[i] <= 5.0 and lv[j] > base + 0.15:
            keep[j] = False
            j += 1
    if sum(keep) < 15:
        return [True] * n
    return keep


def bin_series(t, lv, max_bins=240):
    span = t[-1] - t[0]
    if span <= 0 or len(t) <= max_bins:
        return list(t), list(lv), [1] * len(t)
    w = span / max_bins
    bins = {}
    for a, b in zip(t, lv):
        bins.setdefault(int((a - t[0]) / w), []).append((a, b))
    bt, bl, bc = [], [], []
    for k in sorted(bins):
        pts = bins[k]
        bt.append(median([p[0] for p in pts]))
        bl.append(median([p[1] for p in pts]))
        bc.append(len(pts))
    return bt, bl, bc


def remove_cycles(bt, bl):
    nb = len(bt)
    if nb < 40:
        return bl, []
    span = bt[-1] - bt[0]
    if span < 28:
        return bl, []
    detr = []
    for i in range(nb):
        lo = bisect.bisect_left(bt, bt[i] - 10.5)
        hi = bisect.bisect_right(bt, bt[i] + 10.5)
        detr.append(bl[i] - median(bl[lo:hi]))
    base_sse = sum(x * x for x in detr)
    if base_sse <= 0:
        return bl, []
    out = list(bl)
    terms = []
    for period in (7.0, 1.0):
        if period == 1.0 and span / nb > 0.6:
            continue

        def fit_amp(idxs):
            ss = cc = sc = sy = cy = 0.0
            w = 2.0 * math.pi / period
            for i in idxs:
                s = math.sin(w * bt[i])
                c = math.cos(w * bt[i])
                ss += s * s
                cc += c * c
                sc += s * c
                sy += s * detr[i]
                cy += c * detr[i]
            det = ss * cc - sc * sc
            if abs(det) < 1e-9:
                return 0.0, 0.0
            a = (sy * cc - cy * sc) / det
            b = (cy * ss - sy * sc) / det
            return a, b

        idx_all = list(range(nb))
        a, b = fit_amp(idx_all)
        amp = math.hypot(a, b)
        if amp < 0.05:
            continue
        half = nb // 2
        a1, b1 = fit_amp(idx_all[:half])
        a2, b2 = fit_amp(idx_all[half:])
        amp1, amp2 = math.hypot(a1, b1), math.hypot(a2, b2)
        if min(amp1, amp2) < 0.45 * amp:
            continue
        w = 2.0 * math.pi / period
        sse = 0.0
        for i in idx_all:
            sse += (detr[i] - (a * math.sin(w * bt[i]) + b * math.cos(w * bt[i]))) ** 2
        if sse > 0.82 * base_sse:
            continue
        for i in idx_all:
            out[i] -= a * math.sin(w * bt[i]) + b * math.cos(w * bt[i])
        terms.append((period, a, b))
        base_sse = sse
    return out, terms


class Fits:
    def __init__(self, bt, bl, bl_noise=None):
        self.bt = bt
        self.bl = bl
        self.n = n = len(bt)
        P = [0.0]
        Q = [0.0]
        PX = [0.0]
        PXX = [0.0]
        PXY = [0.0]
        for x, y in zip(bt, bl):
            P.append(P[-1] + y)
            Q.append(Q[-1] + y * y)
            PX.append(PX[-1] + x)
            PXX.append(PXX[-1] + x * x)
            PXY.append(PXY[-1] + x * y)
        self.P, self.Q, self.PX, self.PXX, self.PXY = P, Q, PX, PXX, PXY
        self.total, _ = self.seg_mean(0, n)
        nb_ = bl_noise if bl_noise is not None else bl
        diffs = [nb_[i + 1] - nb_[i] for i in range(len(nb_) - 1)]
        sd = max(1.4826 * median([abs(d) for d in diffs]) / math.sqrt(2), 0.02) if diffs else 0.1
        rho = 0.0
        if len(diffs) > 8:
            dmad = 1.4826 * (mad(diffs) or 0.05)
            keep = [abs(d) <= 3.0 * dmad for d in diffs]
            pairs = [(diffs[i], diffs[i + 1]) for i in range(len(diffs) - 1)
                     if keep[i] and keep[i + 1]]
            if len(pairs) > 8:
                mx = sum(p[0] for p in pairs) / len(pairs)
                my = sum(p[1] for p in pairs) / len(pairs)
                num = sum((p[0] - mx) * (p[1] - my) for p in pairs)
                den = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs)
                                * sum((p[1] - my) ** 2 for p in pairs))
                if den > 0:
                    rho = min(0.85, max(0.0, 1.0 + 2.0 * num / den))
        infl = min(4.5, math.sqrt(1 + rho) / (1 - rho))
        self.sigma = sd * infl

    def seg_mean(self, a, b):
        if b <= a:
            return 0.0, 0.0
        s = self.P[b] - self.P[a]
        m = s / (b - a)
        return (self.Q[b] - self.Q[a]) - s * m, m

    def seg_lin(self, a, b):
        nn = b - a
        if nn < 2:
            return 0.0, (self.P[b] - self.P[a]) / max(nn, 1), 0.0
        sx = self.PX[b] - self.PX[a]
        sy = self.P[b] - self.P[a]
        sxx = self.PXX[b] - self.PXX[a]
        sxy = self.PXY[b] - self.PXY[a]
        syy = self.Q[b] - self.Q[a]
        den = nn * sxx - sx * sx
        if den <= 0:
            return 0.0, sy / nn, 0.0
        sl = (nn * sxy - sx * sy) / den
        ic = (sy - sl * sx) / nn
        sse = syy - 2 * ic * sy - 2 * sl * sxy + nn * ic * ic + 2 * ic * sl * sx + sl * sl * sxx
        return sl, ic, max(sse, 0.0)

    def se(self, na, nb_):
        return self.sigma * math.sqrt(1.0 / max(na, 1) + 1.0 / max(nb_, 1))

    def clear(self, shift, na, nb_, mult=3.5):
        return shift >= 0.13 and shift >= mult * self.se(na, nb_)

    def bic(self, sse, p):
        return self.n * math.log(max(sse, 1e-12) / self.n) + p * math.log(max(self.n, 3))

    def best_step(self):
        bt, n = self.bt, self.n
        best = None
        for k in range(3, n - 3):
            if bt[k] - bt[0] < 10 or bt[-1] - bt[k] < 14:
                continue
            s1, m1 = self.seg_mean(0, k)
            s2, m2 = self.seg_mean(k, n)
            s = s1 + s2
            if best is None or s < best[0]:
                best = (s, k, m1, m2)
        return best

    def best_ramp(self):
        bt, n = self.bt, self.n
        best = None
        for k1 in range(3, n - 4):
            if bt[k1] - bt[0] < 10:
                continue
            s1, m1 = self.seg_mean(0, k1)
            for k2 in range(k1 + 2, n - 2):
                if bt[-1] - bt[k2] < 8 or bt[k2] - bt[k1] > 60:
                    continue
                if bt[-1] - bt[k1] < 14:
                    continue
                s3, m3 = self.seg_mean(k2, n)
                if m3 <= m1:
                    continue
                x0, x1 = bt[k1], bt[k2]
                b = (m3 - m1) / (x1 - x0)
                a = m1 - b * x0
                nn = k2 - k1
                sx = self.PX[k2] - self.PX[k1]
                sy = self.P[k2] - self.P[k1]
                sxx = self.PXX[k2] - self.PXX[k1]
                sxy = self.PXY[k2] - self.PXY[k1]
                syy = self.Q[k2] - self.Q[k1]
                sr = syy - 2 * a * sy - 2 * b * sxy + nn * a * a + 2 * a * b * sx + b * b * sxx
                s = s1 + max(sr, 0.0) + s3
                if best is None or s < best[0]:
                    best = (s, k1, k2, m1, b, a, m3)
        return best

    def best_spike(self):
        bt, n = self.bt, self.n
        best = None
        for k1 in range(3, n - 4):
            if bt[k1] - bt[0] < 10 or bt[-1] - bt[k1] < 14:
                continue
            s1, m1 = self.seg_mean(0, k1)
            for k2 in range(k1 + 2, n - 2):
                if bt[-1] - bt[k2] < 4:
                    continue
                s2, m2 = self.seg_mean(k1, k2)
                if m2 <= m1:
                    continue
                s3, m3 = self.seg_mean(k2, n)
                if m2 <= m3:
                    continue
                s = s1 + s2 + s3
                if best is None or s < best[0]:
                    best = (s, k1, k2, m1, m2, m3)
        return best

    def best_rise(self):
        bt, bl, n = self.bt, self.bl, self.n
        out = {}
        for k in range(3, n - 3):
            if bt[k] - bt[0] < 10 or bt[-1] - bt[k] < 14:
                continue
            s1, m1 = self.seg_mean(0, k)
            bk = bt[k]
            # Single pass for all polynomial sums (SSEs via LS identities
            # syy - beta'X'y, so no second pass over the segment).
            sxx = sxy = sx2 = sx3 = t2 = syy = 0.0
            for i in range(k, n):
                x = bt[i] - bk
                y = bl[i] - m1
                x2 = x * x
                sxx += x2
                sxy += x * y
                sx2 += x2 * x
                sx3 += x2 * x2
                t2 += x2 * y
                syy += y * y
            if sxx <= 0:
                continue
            T = bt[-1] - bk
            sl = sxy / sxx
            if sl > 0:
                s = s1 + max(syy - sl * sxy, 0.0)
                if "lin" not in out or s < out["lin"][0]:
                    out["lin"] = (s, k, m1, sl)
            det = sxx * sx3 - sx2 * sx2
            if abs(det) > 1e-12:
                b = (sxy * sx3 - t2 * sx2) / det
                c = (sxx * t2 - sx2 * sxy) / det
                end_slope = b + 2 * c * T
                if end_slope > 0 and b + c * T > 0:
                    s = s1 + max(syy - (b * sxy + c * t2), 0.0)
                    if "quad" not in out or s < out["quad"][0]:
                        out["quad"] = (s, k, m1, b, c)
            for tau in (4.0, 10.0, 25.0):
                spp = spy = 0.0
                for i in range(k, n):
                    p = math.log1p((bt[i] - bk) / tau)
                    spp += p * p
                    spy += p * (bl[i] - m1)
                if spp <= 0:
                    continue
                A = spy / spp
                if A <= 0:
                    continue
                s = s1 + max(syy - A * spy, 0.0)
                if "log" not in out or s < out["log"][0]:
                    out["log"] = (s, k, m1, A, tau)
            if T > 20:
                tk = 0.45 * T
                s11 = s12 = s22 = u1 = u2 = 0.0
                for i in range(k, n):
                    x = bt[i] - bk
                    y = bl[i] - m1
                    b1 = x if x < tk else tk
                    b2 = x - tk if x > tk else 0.0
                    s11 += b1 * b1
                    s12 += b1 * b2
                    s22 += b2 * b2
                    u1 += b1 * y
                    u2 += b2 * y
                det2 = s11 * s22 - s12 * s12
                if abs(det2) > 1e-12:
                    s1v = (u1 * s22 - u2 * s12) / det2
                    s2v = (s11 * u2 - s12 * u1) / det2
                    if s1v > 0 and s2v > 0:
                        s = s1 + max(syy - (s1v * u1 + s2v * u2), 0.0)
                        den = s22 - s12 * s12 / s11 if s11 > 0 else 0.0
                        se_s2 = self.sigma / math.sqrt(den) if den > 0 else 1e9
                        if "two" not in out or s < out["two"][0]:
                            out["two"] = (s, k, m1, s1v, s2v, tk, se_s2)
        return out

    def end_slope(self, a, b):
        if b - a < 3:
            return 0.0, 1e9
        sl, _, _ = self.seg_lin(a, b)
        nn = b - a
        sx = self.PX[b] - self.PX[a]
        sxx = self.PXX[b] - self.PXX[a]
        den = sxx - sx * sx / nn
        if den <= 0:
            return sl, 1e9
        return sl, self.sigma / math.sqrt(den)

    def plateau_ok(self, k0, shift):
        bt, n = self.bt, self.n
        post_span = bt[-1] - bt[k0]
        if post_span < 12:
            return False
        a = bisect.bisect_left(bt, bt[-1] - 0.4 * post_span)
        a = max(a, k0)
        if n - a < 3:
            return False
        sl, se = self.end_slope(a, n)
        climb = sl * (bt[-1] - bt[a])
        still_rising = climb >= 0.25 * shift and sl >= 2.5 * se
        return not still_rising

    def still_rising(self, k, m1, end_level):
        bt, bl, n = self.bt, self.bl, self.n
        post_mean = sum(bl[k:]) / (n - k)
        if end_level - post_mean < 0.04:
            return False
        post_span = bt[-1] - bt[k]
        a1 = bisect.bisect_left(bt, bt[-1] - 0.3 * post_span)
        a1 = max(a1, k)
        a0 = bisect.bisect_left(bt, bt[-1] - 0.6 * post_span)
        a0 = max(a0, k)
        if n - a1 < 2 or a1 - a0 < 2:
            return True
        late = sum(bl[a1:]) / (n - a1)
        mid = sum(bl[a0:a1]) / (a1 - a0)
        inc = late - mid
        return inc >= -0.02


def shape_candidates(F):
    bt, bl, n = F.bt, F.bl, F.n
    cands = []
    st = F.best_step()
    if st:
        s, k, m1, m2 = st
        shift = m2 - m1
        pre_high = sum(1 for i in range(k) if bl[i] > m1 + 0.5 * shift) / max(k, 1)
        if shift > 0 and F.clear(shift, k, n - k) and pre_high <= 0.25 and F.plateau_ok(k, shift):
            cands.append(("step_stable", F.bic(s, 3), bt[k], {"m1": m1, "m2": m2, "k": k}))
    rp = F.best_ramp()
    if rp:
        s, k1, k2, m1, sl, ic, m3 = rp
        shift = m3 - m1
        seg_mean = sum(bl[k1:k2]) / max(k2 - k1, 1)
        pre_high = sum(1 for i in range(k1) if bl[i] > m1 + 0.5 * shift) / max(k1, 1)
        if shift > 0 and seg_mean > m1 + 0.06 and pre_high <= 0.15 and F.clear(shift, k1, n - k2) and F.plateau_ok(k1, shift):
            cands.append(("step_stable", F.bic(s, 5), bt[k1],
                          {"m1": m1, "m2": m3, "k": k1, "k2": k2, "ramp": True}))
    sp = F.best_spike()
    if sp:
        s, k1, k2, m1, m2, m3 = sp
        elev = m2 - m1
        drop = m2 - m3
        peak = m2
        for i in range(k1, k2):
            lo = max(k1, i - 1)
            hi = min(k2, i + 2)
            peak = max(peak, sum(bl[lo:hi]) / (hi - lo))
        ratio = (m3 - m1) / max(peak - m1, elev) if elev > 0 else 1.0
        pre_high = sum(1 for i in range(k1) if bl[i] > m1 + 0.5 * elev) / max(k1, 1)
        bdiff = sorted(bt[i + 1] - bt[i] for i in range(len(bt) - 1))
        med_diff = bdiff[len(bdiff) // 2] if bdiff else 1.0
        gap_before = k1 > 0 and bt[k1] - bt[k1 - 1] > max(6.0, 3.0 * med_diff)
        restart_bump = gap_before and bt[k2] - bt[k1] <= 9
        if not restart_bump and peak - m1 >= 0.22 and pre_high <= 0.15 and F.clear(peak - m1, k1, k2 - k1, mult=2.8) and peak - m3 >= 0.18 and drop >= 0.10:
            thr_e = m1 + 0.7 * elev
            outside = [i for i in range(n) if (i < k1 or i >= k2) and bl[i] > thr_e]
            clusters, cur = [], []
            for i in outside:
                if cur and bt[i] - bt[cur[-1]] > 7:
                    clusters.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                clusters.append(cur)
            clusters = [c for c in clusters if len(c) >= 2]
            recur_max = max([median([bl[i] for i in c]) for c in clusters], default=-1e9)
            recurring = len(clusters) >= 2 and m2 <= recur_max + 0.10
            if not recurring:
                post_span = bt[-1] - bt[k2]
                a = bisect.bisect_left(bt, bt[-1] - 0.4 * post_span)
                a = max(a, k2)
                sl_p, se_p = F.end_slope(a, n)
                climb_p = sl_p * (bt[-1] - bt[a])
                plateau_held = climb_p < max(0.3 * (m3 - m1), 0.12) or sl_p < 2.5 * se_p
                post_q75 = quantile(bl[k2:n], 0.75) if n > k2 else m3
                narrow_bump = bt[k2] - bt[k1] < 3 and ratio > 0.2
                long_elev = bt[k2] - bt[k1] >= 6 and ratio <= 0.55
                if not long_elev and F.clear(m3 - m1, k1, n - k2, mult=4.0) and plateau_held and (post_q75 >= m1 + 0.5 * (peak - m1) or narrow_bump):
                    cands.append(("step_stable", F.bic(s, 5), bt[k1],
                                  {"m1": m1, "m2": m3, "k": k1, "k2": k2, "overshoot": True}))
                elif ratio <= 0.62:
                    cands.append(("spike_recovery", F.bic(s, 5), bt[k1],
                                  {"m1": m1, "m2": m2, "m3": m3, "k": k1, "k2": k2, "dur": bt[k2] - bt[k1]}))
                elif F.clear(m3 - m1, k1, n - k2, mult=4.0):
                    cands.append(("step_stable", F.bic(s, 5), bt[k1],
                                  {"m1": m1, "m2": m3, "k": k1, "k2": k2, "overshoot": True}))
    rises = F.best_rise()
    for fam, p in (("lin", 4), ("quad", 5), ("log", 4), ("two", 5)):
        if fam not in rises:
            continue
        fit = rises[fam]
        s, k, m1 = fit[0], fit[1], fit[2]
        T = bt[-1] - bt[k]
        if fam == "lin":
            end_level = m1 + fit[3] * T
            info = {"m1": m1, "k": k, "fam": fam, "slope": fit[3]}
        elif fam == "quad":
            end_level = m1 + fit[3] * T + fit[4] * T * T
            info = {"m1": m1, "k": k, "fam": fam, "b": fit[3], "c": fit[4]}
            if fit[4] > 0:
                info["vertex"] = bt[k] - fit[3] / (2 * fit[4])
        elif fam == "two":
            end_level = m1 + fit[3] * fit[5] + fit[4] * (T - fit[5])
            info = {"m1": m1, "k": k, "fam": fam, "s1": fit[3], "s2": fit[4], "tk": fit[5], "s2_se": fit[6]}
        else:
            end_level = m1 + fit[3] * math.log1p(T / fit[4])
            info = {"m1": m1, "k": k, "fam": fam, "A": fit[3], "tau": fit[4]}
        R = end_level - m1
        dive = 0.0
        if fam == "quad" and fit[4] > 0 and fit[3] < 0:
            dive = fit[3] * fit[3] / (4.0 * fit[4])
        below = sum(1 for i in range(k, n) if bl[i] < m1 - 0.3 * max(R, 0.0)) / max(n - k, 1)
        hi_idx = [i for i in range(k, n) if bl[i] > m1 + 0.18 * max(R, 0.0)]
        spread = (len(hi_idx) >= 4 and bt[hi_idx[-1]] - bt[hi_idx[0]] >= 8
                  and bt[hi_idx[0]] <= bt[-1] - 8) or (
                  n <= 30 and len(hi_idx) >= 3 and bt[hi_idx[0]] <= bt[-1] - 8
                  and bt[hi_idx[-1]] - bt[hi_idx[0]] >= 8)
        if not spread and len(hi_idx) >= 3:
            pre_hi = [bl[i] for i in range(k, hi_idx[0]) if bt[i] >= bt[hi_idx[0]] - 35]
            if pre_hi and median(pre_hi) >= m1 + 0.08 and bt[hi_idx[0]] - bt[k] >= 14:
                spread = True
        slope_ok = True
        if fam == "lin":
            _, se_sl = F.end_slope(k, n)
            slope_ok = fit[3] >= 2.2 * se_sl
        sustained = True
        if hi_idx and R > 0:
            e0 = hi_idx[0]
            third = (n - e0) // 3
            if third >= 2:
                sustained = median(bl[e0 + third:e0 + 2 * third]) >= m1 + 0.22 * R
        if R >= 0.15 and dive <= 0.25 * R and below <= 0.2 and spread and slope_ok and sustained and F.still_rising(k, m1, end_level):
            info["R"] = R
            cands.append(("sustained_rise", F.bic(s, p), bt[k], info))
    return cands


def pick_candidate(F, cands):
    if not cands:
        return None
    cands.sort(key=lambda c: c[1])
    best = cands[0]
    if best[1] > F.bic(F.total, 1) - 9:
        return None
    bt, n = F.bt, F.n
    ons0 = best[2]
    a = bisect.bisect_left(bt, bt[-1] - max(0.4 * (bt[-1] - ons0), 12.0))
    a = max(a, bisect.bisect_left(bt, ons0 + 2))
    sl, se = F.end_slope(a, n)
    decisive = n - a >= 4 and sl >= 2.0 * se and sl * (bt[-1] - bt[a]) >= 0.05
    if best[0] == "step_stable":
        k0 = best[3]["k"]
        shift = best[3]["m2"] - best[3]["m1"]
        a0 = bisect.bisect_left(bt, bt[k0] - 15)
        if k0 - a0 >= 2 and shift > 0:
            pre_climb = median(F.bl[a0:k0]) - best[3]["m1"]
            if pre_climb >= 0.35 * shift:
                decisive = True
    if best[0] == "step_stable":
        rises = [c for c in cands if c[0] == "sustained_rise"]
        for r in rises:
            if r[1] - best[1] >= 12:
                break
            s2_sig = (r[3].get("fam") == "two"
                      and r[3]["s2"] >= 1.8 * r[3].get("s2_se", 1e9))
            if decisive or s2_sig:
                return rises[0]
    elif best[0] == "sustained_rise":
        steps = [c for c in cands if c[0] == "step_stable"]
        if steps and steps[0][1] - best[1] < 2.5 and not decisive:
            return steps[0]
    elif best[0] == "spike_recovery":
        steps = [c for c in cands if c[0] == "step_stable"]
        if steps and abs(steps[0][2] - best[2]) <= 12 and steps[0][1] - best[1] < 10:
            return steps[0]
    return best


def rule_c_check(at, av, ct, cv):
    if len(cv) < 17:
        return "none", None
    lv = [math.log(x) for x in cv]
    n = len(lv)
    head_n = max(8, int(n * 0.4))
    head = sorted(lv[:head_n])
    head = head[:max(6, int(len(head) * 0.9))]
    base = median(head)
    thr = base + max(0.20, 2.2 * 1.4826 * (mad(head) or 0.03))
    j = n - 1
    skipped = 0
    while j >= 0 and lv[j] <= base + 0.18 and skipped < 3:
        j -= 1
        skipped += 1
    cnt_r = 0
    while j >= 0 and lv[j] > base + 0.18 and cnt_r < 8:
        cnt_r += 1
        j -= 1
    if 2 <= cnt_r <= 8 and j >= 2:
        first_t = ct[j + 1]
        pre_t = max([a for a in at if a < first_t], default=None)
        tail = lv[j + 1:]
        h = max(1, len(tail) // 2)
        if (pre_t is not None and first_t - pre_t >= 6 and at[-1] - first_t < 10
                and lv[-1] < lv[j + 1] - 0.12
                and median(tail[h:]) < median(tail[:h]) - 0.06):
            return "restart", first_t
    j = n - 1
    cnt = 0
    dips = 0
    while j >= 0:
        if lv[j] > thr:
            cnt += 1
            j -= 1
        elif dips < 2 and cnt >= 1 and j >= 1 and lv[j - 1] > thr:
            dips += 1
            j -= 1
        else:
            break
    if not (2 <= cnt <= 6) or j < 4 or n - 1 - j > 9:
        return "none", None
    if cnt == 6 and ct[-1] - ct[j + 1] > 8:
        return "none", None
    if median(lv[j + 1:]) < base + 0.15:
        return "none", None
    first_elev_t = ct[j + 1]
    pre = [a for a in at if a < first_elev_t]
    if not pre:
        return "none", None
    mid = 0.5 * (pre[-1] + first_elev_t)
    if at[-1] - mid >= 7:
        return "none", None
    if first_elev_t - pre[-1] >= 6:
        tail = lv[j + 1:]
        h = max(1, len(tail) // 2)
        if lv[-1] < lv[j + 1] - 0.15 and median(tail[h:]) < median(tail[:h]) - 0.08:
            return "restart", first_elev_t
    before = lv[max(0, j - 9):j + 1]
    if sum(1 for x in before if x > thr) > 2:
        return "none", None
    tail_level = median(lv[j + 1:])
    earlier_level = quantile(lv[:j + 1], 0.9)
    if tail_level <= earlier_level + 0.10:
        return "none", None
    pre_run = [lv[i] for i in range(max(0, j - 6), j + 1)]
    if pre_run and median(pre_run) >= base + 0.45 * (tail_level - base):
        return "none", None
    tt, tv = ct[:j + 1], cv[:j + 1]
    if len(tt) >= 15 and tt[-1] - tt[0] >= 14:
        bt, bl, _ = bin_series(tt, [math.log(x) for x in tv])
        bl_raw = list(bl)
        bl = [median(bl[max(0, i - 1):i + 2]) for i in range(len(bl))]
        bl, terms = remove_cycles(bt, bl)
        if terms:
            bl_raw = [y - sum(a * math.sin(2 * math.pi * x / per) + b * math.cos(2 * math.pi * x / per)
                              for per, a, b in terms) for x, y in zip(bt, bl_raw)]
        F = Fits(bt, bl, bl_raw)
        cands = shape_candidates(F)
        cand = pick_candidate(F, cands)
        if cand is None and cands:
            cand = min(cands, key=lambda c: c[1])
            if cand[1] > F.bic(F.total, 1) - 6:
                cand = None
        if cand is not None and cand[2] <= first_elev_t - 7:
            return "earlier", (cand, F)
    return "C", None


def refine_step(ct, lv, ons0, m1, m2):
    lo = bisect.bisect_left(ct, ons0 - 35)
    hi = bisect.bisect_right(ct, ons0 + 45)
    xs, ys = ct[lo:hi], lv[lo:hi]
    if len(xs) < 8:
        return ons0
    sm = [median(ys[max(0, i - 1):i + 2]) for i in range(len(ys))]
    n = len(xs)
    # prefix sums for joint LS fits: y = a + b * phi(t)
    Pt = [0.0] * (n + 1)
    Pt2 = [0.0] * (n + 1)
    Py = [0.0] * (n + 1)
    Pty = [0.0] * (n + 1)
    Pyy = [0.0] * (n + 1)
    for i in range(n):
        Pt[i + 1] = Pt[i] + xs[i]
        Pt2[i + 1] = Pt2[i] + xs[i] * xs[i]
        Py[i + 1] = Py[i] + sm[i]
        Pty[i + 1] = Pty[i] + xs[i] * sm[i]
        Pyy[i + 1] = Pyy[i] + sm[i] * sm[i]
    Sy = Py[n]
    Syy = Pyy[n]

    def fit_phi(sphi, sphiphi, sphiy):
        # returns (sse, a, b) for y = a + b*phi given phi sums
        det = n * sphiphi - sphi * sphi
        if det <= 1e-12:
            return None
        b = (n * sphiy - sphi * Sy) / det
        a = (Sy - b * sphi) / n
        sse = Syy - 2 * a * Sy - 2 * b * sphiy + n * a * a + 2 * a * b * sphi + b * b * sphiphi
        return max(sse, 0.0), a, b

    def bic(sse, p):
        return n * math.log(max(sse, 1e-12) / n) + p * math.log(max(n, 3))

    # step model: phi = 1{t > s}; onset candidates are split midpoints
    step_scored = []
    step_ab = None
    s_lo = bisect.bisect_left(xs, ons0 - 20)
    s_hi = bisect.bisect_right(xs, ons0 + 20)
    for s in range(max(3, s_lo), min(n - 2, s_hi)):
        sphi = float(n - s)
        sphiy = Py[n] - Py[s]
        f = fit_phi(sphi, sphi, sphiy)
        if f is None or f[2] <= 0.02:
            continue
        sc_s = bic(f[0], 3)
        step_scored.append((0.5 * (xs[s - 1] + xs[s]), sc_s))
        if step_ab is None or sc_s < step_ab[0]:
            step_ab = (sc_s, f[1], f[2])
    # ramp model: phi = clip((t-t1)/(t2-t1), 0, 1)
    ramp_by_t1 = {}
    t1 = ons0 - 22
    while t1 <= ons0 + 12:
        i1 = bisect.bisect_right(xs, t1)
        dur = 3.0
        while dur <= 60.0:
            t2 = t1 + dur
            if t2 > ons0 + 48:
                break
            i2 = bisect.bisect_right(xs, t2)
            if i1 >= 3 and n - i2 >= 3:
                # sums over mid segment [i1, i2): phi=(t-t1)/dur
                cnt_m = i2 - i1
                st_m = Pt[i2] - Pt[i1]
                st2_m = Pt2[i2] - Pt2[i1]
                sy_m = Py[i2] - Py[i1]
                sty_m = Pty[i2] - Pty[i1]
                sphi_m = (st_m - cnt_m * t1) / dur
                sphiphi_m = (st2_m - 2 * t1 * st_m + cnt_m * t1 * t1) / (dur * dur)
                sphiy_m = (sty_m - t1 * sy_m) / dur
                cnt_p = n - i2
                sphi = sphi_m + cnt_p
                sphiphi = sphiphi_m + cnt_p
                sphiy = sphiy_m + (Py[n] - Py[i2])
                f = fit_phi(sphi, sphiphi, sphiy)
                if f is not None and f[2] > 0.02:
                    sc = bic(f[0], 4)
                    if t1 not in ramp_by_t1 or sc < ramp_by_t1[t1]:
                        ramp_by_t1[t1] = sc
            dur += 2.0 if dur < 20 else 5.0
        t1 += 0.5
    ramp_scored = sorted(ramp_by_t1.items())
    # creep-step model: y = a + b1*clip((t-t1)/(s-t1), 0, 1) + b2*1{t > s}
    # A shallow pre-rise "creep" (pre-onset wander) followed by the main
    # jump at s. Without it, the ramp model absorbs the creep into its
    # slope and reads the onset at the creep's start, days before the
    # jump. Onset here is s; the model is only used when the jump carries
    # at least half the total rise, so true ramps keep the ramp readout.
    cs_by_s = {}
    for s in range(max(3, s_lo), min(n - 2, s_hi)):
        s_t = 0.5 * (xs[s - 1] + xs[s])
        cnt_p = n - s
        s2y = Py[n] - Py[s]
        t1 = max(xs[0], s_t - 32.0)
        while t1 <= s_t - 2.5:
            i1 = bisect.bisect_right(xs, t1)
            if i1 >= 3 and s - i1 >= 2:
                D = s_t - t1
                cnt_m = s - i1
                st_m = Pt[s] - Pt[i1]
                st2_m = Pt2[s] - Pt2[i1]
                sy_m = Py[s] - Py[i1]
                sty_m = Pty[s] - Pty[i1]
                s1_m = (st_m - cnt_m * t1) / D
                s11_m = (st2_m - 2 * t1 * st_m + cnt_m * t1 * t1) / (D * D)
                s1y_m = (sty_m - t1 * sy_m) / D
                S1 = s1_m + cnt_p
                S11 = s11_m + cnt_p
                S12 = float(cnt_p)
                S1y = s1y_m + s2y
                G = [[float(n), S1, float(cnt_p)],
                     [S1, S11, S12],
                     [float(cnt_p), S12, float(cnt_p)]]
                sol = _solve_lin(G, [Sy, S1y, s2y])
                if sol is not None:
                    a_c, b1, b2 = sol
                    if b2 > 0.02 and b1 > -0.02 and b1 + b2 > 0.05:
                        sse = Syy - (a_c * Sy + b1 * S1y + b2 * s2y)
                        sc = bic(max(sse, 0.0), 5)
                        if s_t not in cs_by_s or sc < cs_by_s[s_t][0]:
                            cs_by_s[s_t] = (sc, b1, b2)
            t1 += 1.0
    cs_scored = sorted((tt, vv[0]) for tt, vv in cs_by_s.items())

    def post_mean(scored):
        if not scored:
            return None, None
        smin = min(s for _, s in scored)
        num = 0.0
        den = 0.0
        for t, s in scored:
            w = math.exp(-(s - smin) / 2.0)
            if w < 1e-4:
                continue
            num += w * t
            den += w
        return (num / den if den > 0 else None), smin

    on_step, sc_step = post_mean(step_scored)
    on_ramp, sc_ramp = post_mean(ramp_scored)
    on_cs, sc_cs = post_mean(cs_scored)
    jumpfrac = 0.0
    if cs_by_s:
        _, b1_best, b2_best = min(cs_by_s.values(), key=lambda vv: vv[0])
        if b1_best + b2_best > 0:
            jumpfrac = b2_best / (b1_best + b2_best)
    on = None
    # The margin scales with the window count: creep-step must cut the
    # ramp's SSE by roughly a quarter or more, not merely win on BIC.
    # A true ramp with a noisy second half can win a few BIC points by
    # absorbing the asymmetry into a jump; dev-4-style creep (wander
    # rising to half the step height before the jump) wins by far more.
    if (on_cs is not None and jumpfrac >= 0.4
            and (sc_ramp is None or sc_cs < sc_ramp - max(10.0, 0.25 * n))
            and (sc_step is None or sc_cs < sc_step + 4.0)):
        on = on_cs
    elif on_ramp is not None and (sc_step is None or sc_ramp < sc_step - 2.0):
        on = on_ramp
    elif on_step is not None:
        on = on_step
    if on is None:
        return ons0
    if step_ab is not None:
        _, a_s, b_s = step_ab
        if b_s > 0.05:
            post = [sm[i] for i in range(n) if on + 18 <= xs[i] <= on + 48]
            early = [sm[i] for i in range(n) if on - 2 <= xs[i] <= on + 18]
            if len(post) >= 3 and early and max(early) > median(post) + 0.3 * b_s:
                lvl = a_s + 0.5 * b_s
                for i in range(n):
                    if xs[i] < on - 18:
                        continue
                    if xs[i] > on + 6:
                        break
                    if sm[i] >= lvl and (i + 2 >= n or sm[i + 2] >= a_s + 0.3 * b_s):
                        return xs[i]
    return on


# --- GLS rise-onset estimator (rebuilt after VM swap; prefix-sum version) ---
# Stage A: binned plain-LS grid -> rho estimate. Stage B: GLS grid on raw
# points with three family tiers (main / log / accel) combined by a
# penalized joint posterior mean. Polynomial/hinge families use O(1)
# prefix-sum GLS fits; log/pow15 use direct transformed sums. Stage C:
# local GLS refit. Segment shape correction (accel vertex / free-kink
# two-seg) on top.

_KAPPA = 3.0
_TEMP_DIV = 1.5
_PEN_LOG = 0.0
_PEN_ACCEL = 6.0
_USE_LOCAL = True
_USE_VERTEX = True
_VERTEX_MODE = "blend"
_SEG_MARGIN = 2.0
_SEG_TWO_BLEND = 0.5

_MAIN_FAMS = ("lin", "two30", "two45", "two60")
_LOG_FAMS = ("log5", "log12", "log30")
_ACCEL_FAMS = ("quad", "sq", "pow15")
_PREFIX_FAMS = ("lin", "quad", "sq", "two30", "two45", "two60")
_DIRECT_FAMS = ("pow15", "log5", "log12", "log30")

_BINOML = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1))


def _solve_lin(G, g):
    n = len(g)
    if n == 2:
        det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
        if abs(det) < 1e-12:
            return None
        return [(g[0] * G[1][1] - g[1] * G[0][1]) / det,
                (G[0][0] * g[1] - G[1][0] * g[0]) / det]
    if n == 3:
        a, b, c = G[0]
        d, e, f = G[1]
        h, i, j = G[2]
        A = e * j - f * i
        B = c * i - b * j
        C = b * f - c * e
        det = a * A + d * B + h * C
        if abs(det) < 1e-12:
            return None
        return [(g[0] * A + g[1] * B + g[2] * C) / det,
                (g[0] * (f * h - d * j) + g[1] * (a * j - c * h) + g[2] * (c * d - a * f)) / det,
                (g[0] * (d * i - e * h) + g[1] * (b * h - a * i) + g[2] * (a * e - b * d)) / det]
    A = [list(G[i]) + [g[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        if abs(A[p][c]) < 1e-12:
            return None
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        for r in range(n):
            if r != c and A[r][c] != 0.0:
                f = A[r][c] / piv
                for k in range(c, n + 1):
                    A[r][k] -= f * A[c][k]
    return [A[i][n] / A[i][i] for i in range(n)]


def _ps(P, a, b):
    return P[b] - P[a]


class _GLSPrep:
    """Prefix sums for GLS fits with per-step AR(1) whitening.

    Transformed rows: z_i = y_i - rho_i*y_{i-1}, phi~_i = phi_i - rho_i*phi_{i-1}
    (rho_0 = 0, phi_{-1} = 0). For polynomial bases phi_d(t) = (t-tau)_+^d the
    Gram entries expand into range sums of:
      T[p]: sum t^p            C[p][q]: sum rho_i t_i^p t_{i-1}^q
      D[p]: sum rho_i^2 t_{i-1}^p   Z[p]: sum z_i t_i^p
      W[p]: sum rho_i z_i t_{i-1}^p  ZZ: sum z_i^2
    Per-tau shared sums (mono/cross/rho2/gz) feed all family Grams.
    """

    def __init__(self, xs, ys, rho):
        self.xs = xs
        self.ys = ys
        self.n = n = len(xs)
        dts = [xs[i + 1] - xs[i] for i in range(n - 1)]
        dtmed = median(dts) if dts else 1.0
        if dtmed <= 0:
            dtmed = 1.0
        self.dtmed = dtmed
        rho_i = [0.0] * n
        z = [0.0] * n
        for i in range(n):
            if i == 0:
                z[i] = ys[0]
            else:
                rho_i[i] = rho ** ((xs[i] - xs[i - 1]) / dtmed) if rho > 0 else 0.0
                z[i] = ys[i] - rho_i[i] * ys[i - 1]
        self.rho_i = rho_i
        self.z = z
        self.T = [[0.0] * (n + 1) for _ in range(5)]
        self.C = [[[0.0] * (n + 1) for _ in range(3)] for _ in range(3)]
        self.D = [[0.0] * (n + 1) for _ in range(5)]
        self.Z = [[0.0] * (n + 1) for _ in range(3)]
        self.W = [[0.0] * (n + 1) for _ in range(3)]
        self.ZZ = [0.0] * (n + 1)
        for i in range(n):
            t = xs[i]
            tp = [1.0, t, t * t, t ** 3, t ** 4]
            for p in range(5):
                self.T[p][i + 1] = self.T[p][i] + tp[p]
            for p in range(3):
                self.Z[p][i + 1] = self.Z[p][i] + z[i] * tp[p]
            self.ZZ[i + 1] = self.ZZ[i] + z[i] * z[i]
            if i >= 1:
                tm = xs[i - 1]
                tmp = [1.0, tm, tm * tm, tm ** 3, tm ** 4]
                ri = rho_i[i]
                for p in range(3):
                    for q in range(3):
                        self.C[p][q][i + 1] = self.C[p][q][i] + ri * tp[p] * tmp[q]
                    self.W[p][i + 1] = self.W[p][i] + ri * z[i] * tmp[p]
                for p in range(5):
                    self.D[p][i + 1] = self.D[p][i] + ri * ri * tmp[p]
            else:
                for p in range(3):
                    for q in range(3):
                        self.C[p][q][i + 1] = self.C[p][q][i]
                    self.W[p][i + 1] = self.W[p][i]
                for p in range(5):
                    self.D[p][i + 1] = self.D[p][i]
        self.Szz = self.ZZ[n]
        self._ts_cache = {}
        self.G00 = n - 2 * self.C[0][0][n] + self.D[0][n]
        self.g0 = self.Z[0][n] - self.W[0][n]

    def tau_sums(self, tau):
        """Shared per-tau sums: (k, mono[5], cross[3][3], rho2[5], gz[3]).

        Binomial expansions of (t-tau)^m range sums, written out explicitly
        (this runs thousands of times per case; loop overhead dominated)."""
        cached = self._ts_cache.get(tau)
        if cached is not None:
            return cached
        n = self.n
        k = bisect.bisect_right(self.xs, tau)
        k1 = k + 1
        T = self.T
        C = self.C
        D = self.D
        Z = self.Z
        W = self.W
        t2 = tau * tau
        t3 = t2 * tau
        t4 = t2 * t2
        dT0 = T[0][n] - T[0][k]
        dT1 = T[1][n] - T[1][k]
        dT2 = T[2][n] - T[2][k]
        dT3 = T[3][n] - T[3][k]
        dT4 = T[4][n] - T[4][k]
        mono = [dT0,
                dT1 - tau * dT0,
                dT2 - 2 * tau * dT1 + t2 * dT0,
                dT3 - 3 * tau * dT2 + 3 * t2 * dT1 - t3 * dT0,
                dT4 - 4 * tau * dT3 + 6 * t2 * dT2 - 4 * t3 * dT1 + t4 * dT0]
        dD0 = D[0][n] - D[0][k1]
        dD1 = D[1][n] - D[1][k1]
        dD2 = D[2][n] - D[2][k1]
        dD3 = D[3][n] - D[3][k1]
        dD4 = D[4][n] - D[4][k1]
        rho2 = [dD0,
                dD1 - tau * dD0,
                dD2 - 2 * tau * dD1 + t2 * dD0,
                dD3 - 3 * tau * dD2 + 3 * t2 * dD1 - t3 * dD0,
                dD4 - 4 * tau * dD3 + 6 * t2 * dD2 - 4 * t3 * dD1 + t4 * dD0]
        c00 = C[0][0][n] - C[0][0][k1]
        c01 = C[0][1][n] - C[0][1][k1]
        c02 = C[0][2][n] - C[0][2][k1]
        c10 = C[1][0][n] - C[1][0][k1]
        c11 = C[1][1][n] - C[1][1][k1]
        c12 = C[1][2][n] - C[1][2][k1]
        c20 = C[2][0][n] - C[2][0][k1]
        c21 = C[2][1][n] - C[2][1][k1]
        c22 = C[2][2][n] - C[2][2][k1]
        cross = [[c00,
                  c01 - tau * c00,
                  c02 - 2 * tau * c01 + t2 * c00],
                 [c10 - tau * c00,
                  c11 - tau * c10 - tau * c01 + t2 * c00,
                  c12 - 2 * tau * c11 + t2 * c10 - tau * c02 + 2 * t2 * c01 - t3 * c00],
                 [c20 - 2 * tau * c10 + t2 * c00,
                  c21 - tau * c20 - 2 * tau * c11 + 2 * t2 * c10 + t2 * c01 - t3 * c00,
                  c22 - 2 * tau * c21 + t2 * c20 - 2 * tau * c12 + 4 * t2 * c11
                  - 2 * t3 * c10 + t2 * c02 - 2 * t3 * c01 + t4 * c00]]
        zw0 = (Z[0][n] - Z[0][k]) - (W[0][n] - W[0][k1])
        zw1 = (Z[1][n] - Z[1][k]) - (W[1][n] - W[1][k1])
        zw2 = (Z[2][n] - Z[2][k]) - (W[2][n] - W[2][k1])
        gz = [self.g0, zw1 - tau * zw0, zw2 - 2 * tau * zw1 + t2 * zw0]
        out = (k, mono, cross, rho2, gz)
        self._ts_cache[tau] = out
        return out

    def _g01(self, S, tau):
        """Gram entries (G00, G01, G11) for basis (1, (t-tau)+)."""
        k, mono, cross, rho2, gz = S
        if k < self.n:
            dk = self.xs[k] - tau
            rk = self.rho_i[k]
        else:
            dk = 0.0
            rk = 0.0
        v01 = mono[1] - cross[0][1] - cross[1][0] + rho2[1] - rk * dk
        v11 = mono[2] - 2 * cross[1][1] + rho2[2]
        return self.G00, v01, v11

    def hinge_gram(self, S, tau, tk):
        """Gram/g for basis (1, min(x,tk), (x-tk)+), x=(t-tau)+."""
        S2 = self.tau_sums(tau + tk)
        k2, mono2, cross2, rho22, gz2 = S2
        g00, gx01, gx11 = self._g01(S, tau)
        _, g201, g211 = self._g01(S2, tau + tk)
        Gx2 = ((mono2[2] + tk * mono2[1])
               - (cross2[1][1] + tk * cross2[0][1])
               - (cross2[1][1] + tk * cross2[1][0])
               + (rho22[2] + tk * rho22[1]))
        if k2 < self.n:
            Gx2 -= self.rho_i[k2] * (self.xs[k2 - 1] - tau) * (self.xs[k2] - tau - tk)
        G = [[g00, gx01 - g201, g201],
             [gx01 - g201, gx11 - 2 * Gx2 + g211, Gx2 - g211],
             [g201, Gx2 - g211, g211]]
        g = [self.g0, S[4][1] - gz2[1], gz2[1]]
        return G, g, k2


def _poly_fit(prep, tau, fam, S=None):
    xs = prep.xs
    n = prep.n
    T = xs[-1] - tau
    if T < 10:
        return None
    if S is None:
        S = prep.tau_sums(tau)
    k = S[0]
    if k < 3 or n - k < 5:
        return None
    if fam.startswith("two"):
        tk = float(fam[3:])
        if T <= tk + 5:
            return None
        G, g, k2 = prep.hinge_gram(S, tau, tk)
        if n - k2 < 3:
            return None
        beta = _solve_lin(G, g)
        if beta is None or beta[1] <= 0 or beta[2] <= 0:
            return None
        R = beta[1] * tk + beta[2] * (T - tk)
        if R <= 0.02 or beta[1] * tk < 0.10 * R:
            return None
    else:
        k_, mono, cross, rho2, gz = S
        if k_ < n:
            dk = xs[k_] - tau
            rk = prep.rho_i[k_]
        else:
            dk = 0.0
            rk = 0.0
        g00, v01, v11 = prep._g01(S, tau)
        if fam == "lin":
            G = [[g00, v01], [v01, v11]]
            g = [gz[0], gz[1]]
        else:
            v02 = mono[2] - cross[0][2] - cross[2][0] + rho2[2] - rk * dk * dk
            v22 = mono[4] - 2 * cross[2][2] + rho2[4]
            if fam == "sq":
                G = [[g00, v02], [v02, v22]]
                g = [gz[0], gz[2]]
            else:  # quad
                v12 = mono[3] - cross[1][2] - cross[2][1] + rho2[3]
                G = [[g00, v01, v02], [v01, v11, v12], [v02, v12, v22]]
                g = [gz[0], gz[1], gz[2]]
        beta = _solve_lin(G, g)
        if beta is None:
            return None
        if fam == "lin":
            if beta[1] <= 0:
                return None
            R = beta[1] * T
        elif fam == "sq":
            if beta[1] <= 0:
                return None
            R = beta[1] * T * T
        else:
            R = beta[1] * T + beta[2] * T * T
            if R <= 0.02 or beta[1] < -0.05 * R / T or beta[1] + 2 * beta[2] * T <= 0:
                return None
        if R <= 0.02:
            return None
    nb = len(beta)
    sse = prep.Szz - sum(beta[a] * g[a] for a in range(nb))
    return max(sse, 0.0), beta, R


def _hinge_sse(prep, tau, tk, S=None):
    """Free-kink two-seg GLS fit (beta>0 only). Returns (sse, beta) or None."""
    if tau + tk >= prep.xs[-1] - 3:
        return None
    if S is None:
        S = prep.tau_sums(tau)
    if S[0] < 3 or prep.n - S[0] < 5:
        return None
    G, g, k2 = prep.hinge_gram(S, tau, tk)
    if prep.n - k2 < 3:
        return None
    beta = _solve_lin(G, g)
    if beta is None or beta[1] <= 0 or beta[2] <= 0:
        return None
    sse = prep.Szz - sum(beta[a] * g[a] for a in range(3))
    return max(sse, 0.0), beta


def _direct_fit(prep, tau, fam):
    """GLS single-basis fit (pow15 / log lags) by direct transformed sums."""
    xs = prep.xs
    n = prep.n
    T = xs[-1] - tau
    if T < 10:
        return None
    k = bisect.bisect_right(xs, tau)
    if k < 3 or n - k < 5:
        return None
    z = prep.z
    rho_i = prep.rho_i
    G01 = 0.0
    G11 = 0.0
    g1 = 0.0
    # Points at or before tau have phi = 0 and contribute nothing (the
    # whitened phi is 0 there too, since the previous phi is 0), so the
    # sums start at index k.
    prev_phi = 0.0
    sqrt = math.sqrt
    if fam == "pow15":
        fT = T * sqrt(T)
        for i in range(k, n):
            x = xs[i] - tau
            ph = x * sqrt(x)
            if i == 0:
                phit = ph
                phit0 = 1.0
            else:
                ri = rho_i[i]
                phit = ph - ri * prev_phi
                phit0 = 1.0 - ri
            G01 += phit0 * phit
            G11 += phit * phit
            g1 += phit * z[i]
            prev_phi = ph
    else:
        lag = float(fam[3:])
        fT = math.log1p(T / lag)
        log1p = math.log1p
        for i in range(k, n):
            x = xs[i] - tau
            ph = log1p(x / lag)
            if i == 0:
                phit = ph
                phit0 = 1.0
            else:
                ri = rho_i[i]
                phit = ph - ri * prev_phi
                phit0 = 1.0 - ri
            G01 += phit0 * phit
            G11 += phit * phit
            g1 += phit * z[i]
            prev_phi = ph
    beta = _solve_lin([[prep.G00, G01], [G01, G11]], [prep.g0, g1])
    if beta is None or beta[1] <= 0:
        return None
    R = beta[1] * fT
    if R <= 0.02:
        return None
    if fam.startswith("log"):
        lag = float(fam[3:])
        if beta[1] * math.log1p(min(20.0, 0.3 * T) / lag) < 0.15 * R:
            return None
    sse = prep.Szz - (beta[0] * prep.g0 + beta[1] * g1)
    return max(sse, 0.0), beta, R


def _rise_grid(xs, ys, prep, taus, kappa, with_direct, direct_stride=1):
    n = len(xs)
    scored_main = []
    scored_log = []
    scored_acc = []
    accel_best = None
    logn = math.log(max(n, 3))
    for ti, tau in enumerate(taus):
        best = None
        bestl = None
        besta = None
        S = prep.tau_sums(tau)
        for fam in _PREFIX_FAMS:
            fit = _poly_fit(prep, tau, fam, S)
            if fit is None:
                continue
            sc = n * math.log(max(fit[0], 1e-12) / n) + kappa * len(fit[1]) * logn
            if fam in _ACCEL_FAMS:
                if besta is None or sc < besta[0]:
                    besta = (sc, fam, fit[1], fit[2])
            elif best is None or sc < best[0]:
                best = (sc, fam, fit[1], fit[2])
        if with_direct and ti % direct_stride == 0:
            for fam in _DIRECT_FAMS:
                fit = _direct_fit(prep, tau, fam)
                if fit is None:
                    continue
                sc = n * math.log(max(fit[0], 1e-12) / n) + kappa * 2 * logn
                if fam in _ACCEL_FAMS:
                    if besta is None or sc < besta[0]:
                        besta = (sc, fam, fit[1], fit[2])
                elif bestl is None or sc < bestl[0]:
                    bestl = (sc, fam, fit[1], fit[2])
        if best is not None:
            scored_main.append((tau, best[0], best[1], best[2], best[3]))
        if bestl is not None:
            scored_log.append((tau, bestl[0], bestl[1], bestl[2], bestl[3]))
        if besta is not None:
            scored_acc.append((tau, besta[0], besta[1], besta[2], besta[3]))
            if accel_best is None or besta[0] < accel_best[1]:
                accel_best = (tau, besta[0], besta[1], besta[2], besta[3])
    return scored_main, scored_log, scored_acc, accel_best


def _joint_mean(scored_main, scored_log, scored_acc, temp_div):
    """Posterior mean over (tau, tier) with per-tier prior penalties.
    Returns (onset, arg_entry, accel_competitive)."""
    tiers = ((scored_main, 0.0), (scored_log, _PEN_LOG), (scored_acc, _PEN_ACCEL))
    smin = None
    arg = None
    acc_best_pen = None
    for scored, pen in tiers:
        for e in scored:
            sp = e[1] + pen
            if smin is None or sp < smin:
                smin = sp
                arg = e
    if smin is None:
        return None, None, False
    for e in scored_acc:
        sp = e[1] + _PEN_ACCEL
        if acc_best_pen is None or sp < acc_best_pen:
            acc_best_pen = sp
    num = 0.0
    den = 0.0
    for scored, pen in tiers:
        for e in scored:
            w = math.exp(-(e[1] + pen - smin) / temp_div)
            if w < 1e-4:
                continue
            num += w * e[0]
            den += w
    if den <= 0:
        return None, None, False
    acc_comp = acc_best_pen is not None and acc_best_pen <= smin + 4.0
    return num / den, arg, acc_comp


def _rise_pred(x, tau, fam, beta):
    xx = max(x - tau, 0.0)
    if fam == "lin":
        return beta[0] + beta[1] * xx
    if fam == "quad":
        return beta[0] + beta[1] * xx + beta[2] * xx * xx
    if fam == "sq":
        return beta[0] + beta[1] * xx * xx
    if fam == "pow15":
        return beta[0] + beta[1] * xx ** 1.5
    if fam.startswith("two"):
        tk = float(fam[3:])
        return beta[0] + beta[1] * min(xx, tk) + beta[2] * max(xx - tk, 0.0)
    lag = float(fam[3:])
    return beta[0] + beta[1] * math.log1p(xx / lag)


def _est_rho(xs, ys, arg):
    if arg is None:
        return 0.0
    tau, _, fam, beta, _ = arg
    res = [ys[i] - _rise_pred(xs[i], tau, fam, beta) for i in range(len(xs))]
    dts = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    dtmed = median(dts) if dts else 1.0
    if dtmed <= 0:
        dtmed = 1.0
    num = 0.0
    den = 0.0
    for i in range(1, len(xs)):
        if xs[i] - xs[i - 1] <= 3 * dtmed:
            num += res[i] * res[i - 1]
            den += res[i - 1] * res[i - 1]
    if den <= 0:
        return 0.0
    rho = num / den
    return min(max(rho, 0.0), 0.85)


def _gls_basis_fit(xs, ys, rho, cols):
    """GLS fit y ~ sum_j beta_j * cols[j](x) (cols[0] should be intercept).
    Direct transformed sums. Returns (sse, beta) or None."""
    n = len(xs)
    nb = len(cols)
    dts = [xs[i + 1] - xs[i] for i in range(n - 1)]
    dtmed = median(dts) if dts else 1.0
    if dtmed <= 0:
        dtmed = 1.0
    G = [[0.0] * nb for _ in range(nb)]
    g = [0.0] * nb
    Szz = 0.0
    prev = None
    prev_y = 0.0
    for i in range(n):
        t = xs[i]
        raw = [c(t) for c in cols]
        if i == 0:
            row = raw
            z = ys[0]
        else:
            ri = rho ** ((t - xs[i - 1]) / dtmed) if rho > 0 else 0.0
            row = [raw[j] - ri * prev[j] for j in range(nb)]
            z = ys[i] - ri * prev_y
        prev = raw
        prev_y = ys[i]
        Szz += z * z
        for a in range(nb):
            g[a] += row[a] * z
            for b in range(nb):
                G[a][b] += row[a] * row[b]
    beta = _solve_lin(G, g)
    if beta is None:
        return None
    sse = Szz - sum(beta[a] * g[a] for a in range(nb))
    return max(sse, 0.0), beta


def _gls_free(xs, ys, rho, degs):
    """Free GLS polynomial fit (basis t^degs). Returns (sse, beta) or None."""
    return _gls_basis_fit(xs, ys, rho, [lambda t, d=d: t ** d for d in degs])


def _vertex_from(xs, ys, tau0, m, R, rho):
    """Free-quadratic vertex onset from points at/after tau0-5 (GLS)."""
    sel = [i for i in range(len(xs)) if xs[i] >= tau0 - 5]
    if len(sel) < 10:
        return None
    sx = [xs[i] for i in sel]
    sy = [ys[i] for i in sel]
    if len(sx) > 400:
        st = (len(sx) + 399) // 400
        sx = sx[::st]
        sy = sy[::st]
    fq = _gls_free(sx, sy, rho, (0, 1, 2))
    if fq is None:
        return None
    _, bq = fq
    a0, b0, c0 = bq
    if c0 <= 1e-9:
        return None
    xv = -b0 / (2 * c0)
    yv = a0 - b0 * b0 / (4 * c0)
    if yv > m + max(0.08, 0.15 * R):
        return None
    if not (xs[0] <= xv <= xs[-1]):
        return None
    if b0 + 2 * c0 * xs[-1] <= 0:
        return None
    return xv


def _seg_classify(xs, ys, on_m, rho):
    """Classify rise shape on segment [on_m-25, end]: accel sq vs free-kink
    two-seg vs lin. Returns (kind, onset); onset = posterior mean over tau
    within the winning model (temp 1.5)."""
    sel = [i for i in range(len(xs)) if xs[i] >= on_m - 25]
    if len(sel) < 15:
        return None, None
    sx = [xs[i] for i in sel]
    sy = [ys[i] for i in sel]
    if len(sx) > 300:
        st = (len(sx) + 299) // 300
        sx = sx[::st]
        sy = sy[::st]
    n = len(sx)
    logn = math.log(max(n, 3))
    prep = _GLSPrep(sx, sy, rho)

    def score(sse, p):
        return n * math.log(max(sse, 1e-12) / n) + p * logn

    taus = []
    t = max(sx[0] + 3, on_m - 32)
    while t <= on_m + 12:
        taus.append(t)
        t += 1.0
    if not taus:
        return None, None
    res = {"accel": [], "two": [], "lin": []}
    for tau in taus:
        S = prep.tau_sums(tau)
        f = _poly_fit(prep, tau, "lin", S)
        if f is not None:
            res["lin"].append((tau, score(f[0], 3)))
        f = _poly_fit(prep, tau, "sq", S)
        if f is not None:
            res["accel"].append((tau, score(f[0], 3)))
        best_t = None
        tk = 8.0
        while tk <= 64.0:
            f = _hinge_sse(prep, tau, tk, S)
            if f is not None:
                sc = score(f[0], 5)
                if best_t is None or sc < best_t:
                    best_t = sc
            tk += 7.0
        if best_t is not None:
            res["two"].append((tau, best_t))
    best = {}
    onset = {}
    for kind, lst in res.items():
        if not lst:
            continue
        smin = min(s for _, s in lst)
        num = 0.0
        den = 0.0
        for tau, s in lst:
            w = math.exp(-(s - smin) / 1.5)
            if w < 1e-4:
                continue
            num += w * tau
            den += w
        best[kind] = smin
        onset[kind] = num / den if den > 0 else None
    if not best:
        return None, None
    order = sorted(best.items(), key=lambda kv: kv[1])
    kind, sc = order[0]
    if len(order) > 1 and order[1][1] - sc < _SEG_MARGIN:
        return "lin", onset.get("lin")
    return kind, onset.get(kind)


def refine_rise(ct, lv, ons0, info=None):
    n = len(ct)
    if n < 20:
        return ons0
    sm = [median(lv[max(0, i - 1):i + 2]) for i in range(n)]
    span = ct[-1] - ct[0]
    # ---- stage A: binned plain-LS grid ----
    bw = max(0.6, span / 190.0)
    bt = []
    bl = []
    i = 0
    while i < n:
        j = i
        acc = []
        while j < n and ct[j] - ct[i] < bw:
            acc.append(sm[j])
            j += 1
        bt.append(0.5 * (ct[i] + ct[j - 1]))
        bl.append(median(acc))
        i = j
    if len(bt) < 15:
        return ons0
    prep_a = _GLSPrep(bt, bl, 0.0)
    taus = []
    t = bt[0] + 8
    step_a = max(bw * 0.5, span / 300.0)
    while t <= bt[-1] - 14:
        taus.append(t)
        t += step_a
    sm_, sl_, sa_, _ = _rise_grid(bt, bl, prep_a, taus, _KAPPA, span <= 600)
    on_a, arg_a, _ = _joint_mean(sm_, sl_, sa_, _TEMP_DIV)
    if on_a is None or arg_a[4] < 0.10:
        return ons0
    # ---- stage B: GLS grid on raw points (strided to <=350) ----
    rho = _est_rho(ct, sm, arg_a)
    if n > 350:
        st = (n + 349) // 350
        bx = ct[::st]
        by = sm[::st]
    else:
        bx, by = ct, sm
    prep_b = _GLSPrep(bx, by, rho)
    taus_b = []
    t = bx[0] + 8
    # Cap the grid at ~350 taus on long spans: a fixed 0.5-day step makes
    # stage B quadratic in span and blows the per-case time limit. Stage C
    # refits locally at 0.5-day resolution over a window widened with the
    # coarse step, so onset precision is preserved. Spans up to 600 days
    # keep the original 0.5-day step unchanged.
    span_b = bx[-1] - bx[0]
    step_b = 0.5 if span_b <= 600 else span_b / 350.0
    while t <= bx[-1] - 14:
        taus_b.append(t)
        t += step_b
    sm_b, sl_b, sa_b, accel_b = _rise_grid(bx, by, prep_b, taus_b, _KAPPA, True,
                                           direct_stride=2 if len(bx) <= 300 else (3 if span_b <= 600 else 4))
    on_b, arg_b, _ = _joint_mean(sm_b, sl_b, sa_b, _TEMP_DIV)
    if on_b is None:
        return on_a
    on = on_b
    # ---- stage C: local GLS refit ----
    if _USE_LOCAL:
        si = bisect.bisect_left(ct, on - 40)
        xs2 = ct[si:]
        ys2 = sm[si:]
        cap_c = 600 if step_b <= 0.5 else 400
        if len(xs2) > cap_c:
            st = (len(xs2) + cap_c - 1) // cap_c
            xs2 = xs2[::st]
            ys2 = ys2[::st]
        if len(xs2) >= 20:
            prep_c = _GLSPrep(xs2, ys2, rho)
            win_c = max(14.0, 3.0 * step_b)
            lo_c = max(xs2[0] + 6, on - win_c)
            hi_c = min(xs2[-1] - 12, on + win_c)
            if hi_c > lo_c:
                taus_c = []
                t = lo_c
                while t <= hi_c:
                    taus_c.append(t)
                    t += 0.5
                sm_c, sl_c, sa_c, _ = _rise_grid(xs2, ys2, prep_c, taus_c, _KAPPA, True,
                                                 direct_stride=1 if step_b <= 0.5 else 2)
                on_c, _, _ = _joint_mean(sm_c, sl_c, sa_c, _TEMP_DIV)
                if on_c is not None:
                    on = on_c
    # ---- segment shape correction: accel vertex / two-seg onset ----
    if _USE_VERTEX and _VERTEX_MODE != "off":
        kind, on_seg = _seg_classify(ct, sm, on, rho)
        if kind == "accel" and on_seg is not None:
            xv = _vertex_from(ct, sm, on_seg, arg_b[3][0], arg_b[4], rho)
            cand = on_seg
            if xv is not None and abs(xv - on_seg) <= 25:
                cand = xv if _VERTEX_MODE == "full" else 0.5 * (on_seg + xv)
            if abs(cand - on) <= 40:
                on = cand
        elif kind == "two" and on_seg is not None and abs(on_seg - on) <= 25:
            on = (1.0 - _SEG_TWO_BLEND) * on + _SEG_TWO_BLEND * on_seg
    return min(max(on, ct[0]), ct[-1])

def refine_spike(ct, lv, ons0, m1, m2, dur=10.0):
    lo = bisect.bisect_left(ct, ons0 - 35)
    hi = bisect.bisect_right(ct, ons0 + dur + 30)
    xs, ys = ct[lo:hi], lv[lo:hi]
    if len(xs) < 10:
        return ons0
    sm = [median(ys[max(0, i - 1):i + 2]) for i in range(len(ys))]
    n = len(xs)
    # prefix sums for 3-mean split (fall-side anchor + fallback onset)
    Py = [0.0] * (n + 1)
    Pyy = [0.0] * (n + 1)
    for i in range(n):
        Py[i + 1] = Py[i] + sm[i]
        Pyy[i + 1] = Pyy[i] + sm[i] * sm[i]

    def seg_sse(a, b):
        c = b - a
        s = Py[b] - Py[a]
        return (Pyy[b] - Pyy[a]) - s * s / c

    best = None
    for s in range(2, n - 4):
        sa = seg_sse(0, s)
        for e in range(s + 2, n - 1):
            tot = sa + seg_sse(s, e) + seg_sse(e, n)
            if best is None or tot < best[0]:
                best = (tot, s, e)
    if best is None:
        return ons0
    _, s, e = best
    split_on = 0.5 * (xs[s - 1] + xs[s])
    t2_0 = xs[e]
    Syy = Pyy[n]

    Pt = [0.0] * (n + 1)
    Pt2 = [0.0] * (n + 1)
    Pty = [0.0] * (n + 1)
    for i in range(n):
        Pt[i + 1] = Pt[i] + xs[i]
        Pt2[i + 1] = Pt2[i] + xs[i] * xs[i]
        Pty[i + 1] = Pty[i] + xs[i] * sm[i]

    def clip_sums(a, r):
        ia = bisect.bisect_right(xs, a)
        ib = bisect.bisect_left(xs, a + r)
        cnt_m = ib - ia
        st = Pt[ib] - Pt[ia]
        st2 = Pt2[ib] - Pt2[ia]
        sy = Py[ib] - Py[ia]
        sty = Pty[ib] - Pty[ia]
        cnt_f = n - ib
        sc = (st - cnt_m * a) / r + cnt_f
        scc = (st2 - 2 * a * st + cnt_m * a * a) / (r * r) + cnt_f
        scy = (sty - a * sy) / r + (Py[n] - Py[ib])
        return sc, scc, scy, ia, ib

    def clip_form(a, r, t):
        if t <= a:
            return 0.0, 0.0
        if t < a + r:
            return 1.0 / r, -a / r
        return 0.0, 1.0

    def fit_trap(t1, r1, t2, r2):
        # y = a + b*(clip1-clip2) + c*1{t>=t2+r2}; prefix-sum LS
        sc1, scc1, scy1, ia1, ib1 = clip_sums(t1, r1)
        sc2, scc2, scy2, ia2, ib2 = clip_sums(t2, r2)
        bounds = sorted(set([0, ia1, ib1, ia2, ib2, n]))
        s12 = 0.0
        for s_i in range(len(bounds) - 1):
            s, e = bounds[s_i], bounds[s_i + 1]
            if e <= s:
                continue
            a1c, b1c = clip_form(t1, r1, xs[s])
            a2c, b2c = clip_form(t2, r2, xs[s])
            if (a1c == 0.0 and b1c == 0.0) or (a2c == 0.0 and b2c == 0.0):
                continue
            s12 += (a1c * a2c * (Pt2[e] - Pt2[s])
                    + (a1c * b2c + a2c * b1c) * (Pt[e] - Pt[s])
                    + b1c * b2c * (e - s))
        sphi = sc1 - sc2
        sphiphi = scc1 - 2 * s12 + scc2
        sphiy = scy1 - scy2
        ip = bisect.bisect_left(xs, t2 + r2)
        spost = float(n - ip)
        sposty = Py[n] - Py[ip]
        G = [[float(n), sphi, spost], [sphi, sphiphi, 0.0], [spost, 0.0, spost]]
        g = [Py[n], sphiy, sposty]
        beta = _solve_lin(G, g)
        if beta is None or beta[1] <= 0.05:
            return None
        sse = Syy - sum(beta[a] * g[a] for a in range(3))
        return max(sse, 0.0)

    def bic(sse, p):
        return n * math.log(max(sse, 1e-12) / n) + p * math.log(max(n, 3))

    by_t1 = {}
    t1 = ons0 - 25
    while t1 <= ons0 + 15:
        best_sc = None
        for r1 in (0.5, 2.0, 4.0, 7.0):
            for dt2 in (-4.0, 0.0, 4.0):
                for r2 in (0.5, 3.0, 6.0):
                    sse = fit_trap(t1, r1, t2_0 + dt2, r2)
                    if sse is None:
                        continue
                    sc = bic(sse, 5)
                    if best_sc is None or sc < best_sc:
                        best_sc = sc
        if best_sc is not None:
            by_t1[t1] = best_sc
        t1 += 0.5
    if not by_t1:
        return split_on
    smin = min(by_t1.values())
    num = 0.0
    den = 0.0
    for t, sc in by_t1.items():
        w = math.exp(-(sc - smin) / 2.0)
        if w < 1e-4:
            continue
        num += w * t
        den += w
    if den <= 0:
        return split_on
    on = num / den
    if abs(on - split_on) > 30:
        return split_on
    return on


def classify_active(at, av):
    if len(at) < 15 or at[-1] - at[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    lv_all = [math.log(x) for x in av]
    gkeep = glitch_mask(lv_all)
    ct = [at[i] for i in range(len(at)) if gkeep[i]]
    cv = [av[i] for i in range(len(at)) if gkeep[i]]
    if len(ct) < 15:
        ct, cv = list(at), list(av)
    lv = [math.log(x) for x in cv]
    tkeep = transient_mask(ct, lv)
    ft = [ct[i] for i in range(len(ct)) if tkeep[i]]
    fv = [cv[i] for i in range(len(ct)) if tkeep[i]]
    if len(ft) < 15:
        ft, fv = ct, cv
    flv = [math.log(x) for x in fv]
    bt, bl, _ = bin_series(ft, flv)
    bl_raw = list(bl)
    bl = [median(bl[max(0, i - 1):i + 2]) for i in range(len(bl))]
    bl, terms = remove_cycles(bt, bl)
    if terms:
        flv = [y - sum(a * math.sin(2 * math.pi * x / per) + b * math.cos(2 * math.pi * x / per)
                       for per, a, b in terms) for x, y in zip(ft, flv)]
        bl_raw = [y - sum(a * math.sin(2 * math.pi * x / per) + b * math.cos(2 * math.pi * x / per)
                          for per, a, b in terms) for x, y in zip(bt, bl_raw)]
    c_state, c_data = rule_c_check(at, av, ct, cv)
    if c_state == "C":
        return {"label": "insufficient_data", "onset_time": None}
    if c_state == "earlier":
        cand, F = c_data
        lab, _, ons0, info = cand
        ons = refine_onset(ft, flv, lab, ons0, info)
        return {"label": lab, "onset_time": round(float(ons), 4)}
    if c_state == "restart":
        tt = [x for x in at if x < c_data]
        tv = [av[i] for i in range(len(at)) if at[i] < c_data]
        if len(tt) >= 15 and tt[-1] - tt[0] >= 14:
            return classify_active(tt, tv)
        return {"label": "no_change", "onset_time": None}
    F = Fits(bt, bl, bl_raw)
    cand = pick_candidate(F, shape_candidates(F))
    if cand is None:
        return {"label": "no_change", "onset_time": None}
    lab, _, ons0, info = cand
    ons = refine_onset(ft, flv, lab, ons0, info)
    return {"label": lab, "onset_time": round(float(ons), 4)}


def refine_onset(ft, flv, lab, ons0, info):
    if len(ft) > 2500:
        stride = (len(ft) + 2499) // 2500
        ft = ft[::stride]
        flv = flv[::stride]
    if lab == "step_stable":
        ons = refine_step(ft, flv, ons0, info["m1"], info["m2"])
    elif lab == "sustained_rise":
        ons = refine_rise(ft, flv, ons0, info)
    else:
        ons = refine_spike(ft, flv, ons0, info["m1"], info["m2"], info.get("dur", 10.0))
    return min(max(ons, ft[0]), ft[-1])


def classify(t, v):
    n = len(t)
    if n < 15:
        return {"label": "insufficient_data", "onset_time": None}
    mask = floor_split(v, t)
    at = [t[i] for i in range(n) if mask[i]]
    av = [v[i] for i in range(n) if mask[i]]
    res = classify_active(at, av)
    retry = res["label"] == "no_change" or (
        res["label"] == "insufficient_data" and len(at) >= 10 and at[-1] - at[0] >= 14)
    if retry and (n - len(at) >= 0.25 * n or prefix_like(t, mask)):
        alt = classify_active(list(t), list(v))
        if alt["label"] in CHANGES:
            return alt
    return res


def run_case(t, v):
    try:
        r = classify(t, v)
    except Exception:
        return {"label": "insufficient_data", "onset_time": None}
    lab = r.get("label", "insufficient_data")
    on = r.get("onset_time")
    if lab in ("no_change", "insufficient_data"):
        on = None
    elif on is None or not (t and t[0] <= on <= t[-1]):
        on = float(t[len(t) // 2]) if t else None
    return {"label": lab, "onset_time": (round(float(on), 4) if on is not None else None)}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, encoding="utf-8") as f:
                d = json.loads(f.read().strip())
            t = [float(x) for x in d.get("timestamps", [])]
            v = [float(x) for x in d.get("values", [])]
            if len(t) != len(v):
                m = min(len(t), len(v))
                t, v = t[:m], v[:m]
            pairs = sorted((a, b) for a, b in zip(t, v)
                           if math.isfinite(a) and math.isfinite(b) and b > 0)
            t = [p[0] for p in pairs]
            v = [p[1] for p in pairs]
            r = run_case(t, v)
        except Exception:
            r = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
