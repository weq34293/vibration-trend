import bisect
import glob
import json
import math
import os

CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


def median(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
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
    gaps = sorted(((lv[i + 1] - lv[i], i) for i in range(n - 1)), reverse=True)
    for gap, i in gaps[:3]:
        nlow = i + 1
        nhigh = n - nlow
        if nhigh < 8 or nlow < 2:
            continue
        low_mad = mad(lv[:i + 1])
        med_gap = median(lv[i + 1:]) - median(lv[:i + 1])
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
            xs = [bt[i] - bt[k] for i in range(k, n)]
            ys = [bl[i] - m1 for i in range(k, n)]
            sxx = sum(x * x for x in xs)
            if sxx <= 0:
                continue
            sxy = sum(x * y for x, y in zip(xs, ys))
            sl = sxy / sxx
            if sl > 0:
                s2 = sum((y - sl * x) ** 2 for x, y in zip(xs, ys))
                s = s1 + s2
                if "lin" not in out or s < out["lin"][0]:
                    out["lin"] = (s, k, m1, sl)
            sx2 = sum(x ** 3 for x in xs)
            sx3 = sum(x ** 4 for x in xs)
            t1 = sxy
            t2 = sum(x * x * y for x, y in zip(xs, ys))
            det = sxx * sx3 - sx2 * sx2
            if abs(det) > 1e-12:
                b = (t1 * sx3 - t2 * sx2) / det
                c = (sxx * t2 - sx2 * t1) / det
                end_slope = b + 2 * c * xs[-1]
                if end_slope > 0 and b + c * xs[-1] > 0:
                    s2 = sum((y - (b * x + c * x * x)) ** 2 for x, y in zip(xs, ys))
                    s = s1 + s2
                    if "quad" not in out or s < out["quad"][0]:
                        out["quad"] = (s, k, m1, b, c)
            for tau in (4.0, 10.0, 25.0):
                phi = [math.log1p(x / tau) for x in xs]
                spp = sum(p * p for p in phi)
                if spp <= 0:
                    continue
                A = sum(p * y for p, y in zip(phi, ys)) / spp
                if A <= 0:
                    continue
                s2 = sum((y - A * p) ** 2 for p, y in zip(phi, ys))
                s = s1 + s2
                if "log" not in out or s < out["log"][0]:
                    out["log"] = (s, k, m1, A, tau)
            T = xs[-1]
            if T > 20:
                tk = 0.45 * T
                b1 = [min(x, tk) for x in xs]
                b2 = [max(0.0, x - tk) for x in xs]
                s11 = sum(x * x for x in b1)
                s12 = sum(x * y for x, y in zip(b1, b2))
                s22 = sum(x * x for x in b2)
                u1 = sum(x * y for x, y in zip(b1, ys))
                u2 = sum(x * y for x, y in zip(b2, ys))
                det2 = s11 * s22 - s12 * s12
                if abs(det2) > 1e-12:
                    s1v = (u1 * s22 - u2 * s12) / det2
                    s2v = (s11 * u2 - s12 * u1) / det2
                    if s1v > 0 and s2v > 0:
                        s2 = sum((y - (s1v * a + s2v * b)) ** 2 for a, b, y in zip(b1, b2, ys))
                        s = s1 + s2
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
        if peak - m1 >= 0.26 and pre_high <= 0.15 and F.clear(peak - m1, k1, k2 - k1, mult=3.0) and peak - m3 >= 0.22 and drop >= 0.12:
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
                if F.clear(m3 - m1, k1, n - k2, mult=4.0) and plateau_held and (post_q75 >= m1 + 0.5 * (peak - m1) or narrow_bump):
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
    if best[1] > F.bic(F.total, 1) - 12:
        return None
    bt, n = F.bt, F.n
    ons0 = best[2]
    a = bisect.bisect_left(bt, bt[-1] - max(0.4 * (bt[-1] - ons0), 12.0))
    a = max(a, bisect.bisect_left(bt, ons0 + 2))
    sl, se = F.end_slope(a, n)
    decisive = n - a >= 4 and sl >= 2.2 * se and sl * (bt[-1] - bt[a]) >= 0.07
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
        elif dips == 0 and cnt >= 1 and j >= 1 and lv[j - 1] > thr:
            dips += 1
            j -= 1
        else:
            break
    if not (2 <= cnt <= 6) or j < 4 or n - 1 - j > 7:
        return "none", None
    if cnt == 6 and ct[-1] - ct[j + 1] > 8:
        return "none", None
    if median(lv[j + 1:]) < base + 0.20:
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


def _trimmed_sse(xs, ys, pred):
    res = [y - p for y, p in zip(ys, pred)]
    n = len(res)
    if n < 8:
        return sum(r * r for r in res)
    sub = res[::3] if n > 120 else res
    sd = 1.4826 * mad(sub) or 0.05
    cap = (3.5 * sd) ** 2
    tot = 0.0
    for r in res:
        q = r * r
        tot += q if q < cap else cap
    return tot


def _crossing_onset(ct, lv, base, shift, lo_t, hi_t, frac=0.35):
    rm = [median(lv[max(0, i - 1):i + 2]) for i in range(len(lv))]
    thr = base + frac * shift
    persist = base + 0.55 * shift
    i0 = bisect.bisect_left(ct, lo_t)
    i1 = bisect.bisect_right(ct, hi_t)
    for i in range(i0, i1):
        if rm[i] <= thr:
            continue
        j10 = bisect.bisect_right(ct, ct[i] + 10, i)
        j22 = bisect.bisect_right(ct, ct[i] + 22, i)
        w1 = rm[i:j10]
        w2 = rm[j10:j22]
        if w1 and median(w1) > persist and (not w2 or median(w2) > persist):
            return ct[i]
    return None


def refine_step(ct, lv, ons0, m1, m2):
    lo = bisect.bisect_left(ct, ons0 - 35)
    hi = bisect.bisect_right(ct, ons0 + 45)
    xs, ys = ct[lo:hi], lv[lo:hi]
    if len(xs) < 8:
        return ons0
    pre = [y for x, y in zip(xs, ys) if x < ons0 - 2]
    post = [y for x, y in zip(xs, ys) if x > ons0 + 8]
    base = median(pre) if len(pre) >= 3 else m1
    plat = median(post) if len(post) >= 3 else m2
    shift = plat - base
    if shift <= 0.03:
        base, plat, shift = m1, m2, m2 - m1
    best = None
    s_lo = bisect.bisect_left(xs, ons0 - 18)
    s_hi = bisect.bisect_right(xs, ons0 + 18)
    for s in range(max(3, s_lo), min(len(xs) - 2, s_hi)):
        a, b = ys[:s], ys[s:]
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        if mb <= ma:
            continue
        pred = [ma] * s + [mb] * (len(ys) - s)
        sse = _trimmed_sse(xs, ys, pred)
        if best is None or sse < best[0]:
            best = (sse, 0.5 * (xs[s - 1] + xs[s]))
    step_sse, step_on = best if best else (1e18, ons0)
    best_r = None
    for t1 in [x for x in xs if ons0 - 30 <= x <= ons0 + 10]:
        pre_r = [y for x, y in zip(xs, ys) if x <= t1]
        if len(pre_r) < 3:
            continue
        b_r = median(pre_r)
        for t2 in xs:
            if t2 <= t1 or t2 - t1 > 60 or t2 > ons0 + 45:
                continue
            post_r = [y for x, y in zip(xs, ys) if x >= t2]
            if len(post_r) < 3:
                continue
            p_r = median(post_r)
            if p_r <= b_r + 0.05:
                continue
            pred = [b_r if x <= t1 else p_r if x >= t2
                    else b_r + (p_r - b_r) * (x - t1) / (t2 - t1) for x in xs]
            sse = _trimmed_sse(xs, ys, pred)
            if best_r is None or sse < best_r[0]:
                best_r = (sse, t1, t2)
    if best_r and best_r[0] < 0.88 * step_sse and best_r[2] - best_r[1] >= 12 and best_r[1] >= ons0 - 12:
        return best_r[1]
    cross = _crossing_onset(ct, lv, base, shift, ons0 - 25, ons0 + 12, frac=0.42)
    if cross is not None and 0 <= cross - step_on <= 12:
        return cross
    if best_r and best_r[0] < 0.95 * step_sse and best_r[1] >= ons0 - 25 and cross is None:
        return best_r[1]
    return step_on


def refine_rise(ct, lv, ons0, info=None):
    W = max(75.0, 0.3 * (ct[-1] - ct[0])) if len(ct) > 1 else 75.0
    lo = bisect.bisect_left(ct, ons0 - W)
    hi = bisect.bisect_right(ct, ons0 + W)
    xs, ys = ct[lo:hi], lv[lo:hi]
    if len(xs) < 10:
        return ons0
    best = None
    best_quad = None
    best_lin_plain = None
    best_lin_t0 = None
    t0 = max(xs[0] + 3, ons0 - 35)
    t0_end = ons0 + 30
    while t0 <= t0_end:
        i0 = bisect.bisect_left(xs, t0 - 45)
        seg_x, seg_y = xs[i0:], ys[i0:]
        if len(seg_x) > 350:
            st = (len(seg_x) + 349) // 350
            seg_x, seg_y = seg_x[::st], seg_y[::st]
        k = bisect.bisect_right(seg_x, t0)
        pre = seg_y[:k]
        post_x = [x - t0 for x in seg_x[k:]]
        post_y = seg_y[k:]
        if len(pre) >= 3 and len(post_x) >= 5:
            m1 = median(pre)
            yy = [y - m1 for y in post_y]
            models = []
            sxx = sum(x * x for x in post_x)
            if sxx > 0:
                sl = sum(x * y for x, y in zip(post_x, yy)) / sxx
                if sl > 0:
                    models.append((("lin", sl), [m1] * k + [m1 + sl * x for x in post_x], 1.0))
            sx2 = sum(x ** 3 for x in post_x)
            sx3 = sum(x ** 4 for x in post_x)
            t1 = sum(x * y for x, y in zip(post_x, yy))
            t2 = sum(x * x * y for x, y in zip(post_x, yy))
            det = sxx * sx3 - sx2 * sx2
            if abs(det) > 1e-12:
                b = (t1 * sx3 - t2 * sx2) / det
                c = (sxx * t2 - sx2 * t1) / det
                if b + 2 * c * post_x[-1] > 0:
                    models.append((("quad", b, c),
                                   [m1] * k + [m1 + b * x + c * x * x for x in post_x], 1.02))
            for tau in (4.0, 10.0, 25.0):
                phi = [math.log1p(x / tau) for x in post_x]
                spp = sum(p * p for p in phi)
                if spp > 0:
                    A = sum(p * y for p, y in zip(phi, yy)) / spp
                    if A > 0:
                        models.append((("log", A, tau),
                                       [m1] * k + [m1 + A * p for p in phi], 1.02))
            T = post_x[-1]
            if T > 20:
                tk = 0.4 * T
                b1 = [min(x, tk) for x in post_x]
                b2 = [max(0.0, x - tk) for x in post_x]
                s11 = sum(x * x for x in b1)
                s12 = sum(x * y for x, y in zip(b1, b2))
                s22 = sum(x * x for x in b2)
                u1 = sum(x * y for x, y in zip(b1, yy))
                u2 = sum(x * y for x, y in zip(b2, yy))
                det2 = s11 * s22 - s12 * s12
                if abs(det2) > 1e-12:
                    s1 = (u1 * s22 - u2 * s12) / det2
                    s2 = (s11 * u2 - s12 * u1) / det2
                    if s1 > 0 and s2 > 0:
                        models.append((("two", s1, s2, tk),
                                       [m1] * k +
                                       [m1 + s1 * a + s2 * b for a, b in zip(b1, b2)], 1.03))
            for curve, pred, pen in models:
                sse = _trimmed_sse(seg_x, seg_y, pred) * pen / len(seg_y)
                if best is None or sse < best[0]:
                    best = (sse, t0, m1, curve)
                plain = sum((y - p) ** 2 for y, p in zip(seg_y, pred)) / len(seg_y)
                if curve[0] == "quad" and curve[2] > 0 and (best_quad is None or plain < best_quad[0]):
                    best_quad = (plain, t0, curve[1], curve[2])
                elif curve[0] == "lin" and (best_lin_plain is None or plain < best_lin_plain):
                    best_lin_plain = plain
                    best_lin_t0 = t0
        t0 += 0.25
    if best is None:
        return ons0
    _, t0g, m1, curve = best
    ests = []
    vertex_cands = []
    if info and info.get("vertex") is not None and ons0 - 35 <= info["vertex"] <= ons0 + 15:
        vertex_cands.append(info["vertex"])
    grid_curv = False
    if best_quad is not None and best_quad[3] > 0:
        av2 = best_quad[1] - best_quad[2] / (2 * best_quad[3])
        if ons0 - 35 <= av2 <= ons0 + 15:
            vertex_cands.append(av2)
        if best_lin_plain is not None and best_quad[0] < 0.88 * best_lin_plain:
            grid_curv = True
    ests.extend(vertex_cands)
    ests.append(ons0)
    if best_lin_t0 is not None and abs(best_lin_t0 - ons0) <= 25:
        ests.append(best_lin_t0)
    if curve[0] in ("lin", "log", "two") and not grid_curv and abs(t0g - ons0) <= 20:
        ests.append(t0g)

    def curve_end(x):
        if curve[0] == "lin":
            return curve[1] * x
        if curve[0] == "quad":
            return curve[1] * x + curve[2] * x * x
        if curve[0] == "log":
            return curve[1] * math.log1p(x / curve[2])
        return curve[1] * min(x, curve[3]) + curve[2] * max(0.0, x - curve[3])

    R_hat = max(curve_end(xs[-1] - t0g), median(ys[-5:]) - m1, 0.1)
    wx = [x - t0g for x in xs if x >= t0g - 30]
    wy = [y for x, y in zip(xs, ys) if x >= t0g - 30]
    xr_w = None
    if len(wx) >= 10 and wx[-1] - wx[0] >= 20:
        qw = qfit(wx, wy)
        if qw is not None:
            a0w, b0w, c0w, sse_qw = qw
            _, _, sse_lw = linfit(wx, wy)
            if c0w > 1e-9 and sse_qw < 0.9 * sse_lw:
                xv = -b0w / (2 * c0w)
                yv = a0w - b0w * b0w / (4 * c0w)
                if -45 <= xv <= 30 and yv <= m1 + max(0.10, 0.2 * R_hat):
                    xr_w = xv + math.sqrt(max(m1 - yv, 0.0) / c0w)
    risen = [(x - t0g, y) for x, y in zip(xs, ys) if x >= t0g - 2 and y > m1 + 0.18 * R_hat]
    px = [p[0] for p in risen]
    py = [p[1] for p in risen]
    if len(px) >= 6 and px[-1] - px[0] >= 12:
        qr = qfit(px, py)
        if qr is not None:
            a0, b0, c0, sse_q = qr
            sl_l, ic_l, sse_l = linfit(px, py)
            est_free = None
            vertex = None
            if sse_q < 0.95 * sse_l:
                if c0 > 1e-9:
                    xv = -b0 / (2 * c0)
                    yv = a0 - b0 * b0 / (4 * c0)
                    if -20 <= xv <= 15 and yv <= m1 + max(0.10, 0.2 * R_hat):
                        vertex = t0g + xv
                        est_free = vertex
                if est_free is None:
                    roots = []
                    if abs(c0) > 1e-9:
                        disc = b0 * b0 - 4 * c0 * (a0 - m1)
                        if disc >= 0:
                            sq = math.sqrt(disc)
                            roots = [(-b0 - sq) / (2 * c0), (-b0 + sq) / (2 * c0)]
                    elif abs(b0) > 1e-9:
                        roots = [(m1 - a0) / b0]
                    roots = [r for r in roots if -45 <= r <= 30 and b0 + 2 * c0 * r > -0.01]
                    if roots:
                        est_free = t0g + max(roots)
            elif sl_l > 1e-9:
                r = (m1 - ic_l) / sl_l
                if -45 <= r <= 30:
                    est_free = t0g + r
            if est_free is not None:
                ests.append(est_free)
            if (vertex_cands or vertex is not None) and ((c0 > 1e-9 and sse_q < 0.85 * sse_l) or grid_curv):
                pool = list(vertex_cands)
                if vertex is not None and not vertex_cands:
                    pool.append(vertex)
                if xr_w is not None and t0g - 22 <= t0g + xr_w <= ons0 + 15:
                    pool.append(t0g + xr_w)
                return median(pool)
            if xr_w is not None and sse_q < 0.9 * sse_l and ons0 - 25 <= t0g + xr_w <= ons0 + 15:
                ests.append(t0g + xr_w)
    pre_all = [y for x, y in zip(ct, lv) if x < t0g]
    sd = 1.4826 * (mad(pre_all) or 0.04) if len(pre_all) >= 5 else 0.05

    def curve_slope(x):
        if curve[0] == "lin":
            return curve[1]
        if curve[0] == "quad":
            return curve[1] + 2 * curve[2] * x
        if curve[0] == "log":
            return curve[1] / (curve[2] + x)
        return curve[1] if x < curve[3] else curve[2]

    thr = m1 + max(0.10, 2.0 * sd)
    dep_est = None
    rm = [median(lv[max(0, i - 2):i + 3]) for i in range(len(lv))]
    i0 = bisect.bisect_left(ct, ons0 - 25)
    for i in range(i0, len(ct)):
        if rm[i] <= thr:
            continue
        j15 = bisect.bisect_right(ct, ct[i] + 15, i)
        j35 = bisect.bisect_right(ct, ct[i] + 35, i)
        w1 = rm[i:j15]
        w2 = rm[j15:j35]
        if not w1 or sum(1 for z in w1 if z > m1 + 0.10) < 0.7 * len(w1):
            continue
        if w2 and (sum(1 for z in w2 if z > m1 + 0.10) < 0.7 * len(w2)
                   or median(w2) < median(w1) - 0.05):
            continue
        sl = max(curve_slope(max(ct[i] - t0g, 0.0)), 0.002)
        lag = min((thr - m1) / sl, 12.0)
        dep_est = ct[i] - lag
        ests.append(dep_est)
        break
    last_base = None
    i0 = bisect.bisect_left(ct, ons0 - 40)
    i1 = bisect.bisect_right(ct, ons0 + 20)
    for i in range(i0, i1):
        a = bisect.bisect_left(ct, ct[i] - 12, 0, i)
        b = bisect.bisect_right(ct, ct[i] + 17, i)
        c = bisect.bisect_right(ct, ct[i] + 2, i)
        pre_w = rm[a:i]
        post_w = rm[c:b]
        if len(pre_w) < 3 or len(post_w) < 3:
            continue
        pm, qm = median(pre_w), median(post_w)
        if pm <= m1 + max(0.08, 1.5 * sd) and qm >= m1 + max(0.15, 0.25 * R_hat) and qm > pm + max(0.10, 0.12 * R_hat):
            last_base = ct[i]
    if last_base is not None:
        ests.append(last_base)
    if R_hat < 3.5 * sd and (dep_est is not None or last_base is not None):
        pool = [e for e in (dep_est, last_base) if e is not None] + [ons0]
        return median(pool)
    if not ests:
        return t0g
    return median(ests)


def refine_spike(ct, lv, ons0, m1, m2, dur=10.0):
    lo = bisect.bisect_left(ct, ons0 - 20)
    hi = bisect.bisect_right(ct, ons0 + dur + 18)
    xs, ys = ct[lo:hi], lv[lo:hi]
    if len(xs) < 8:
        return ons0
    best = None
    s_lo = bisect.bisect_left(xs, ons0 - 12)
    s_hi = bisect.bisect_right(xs, ons0 + 10)
    for s in range(max(3, s_lo), min(len(xs) - 3, s_hi)):
        e = bisect.bisect_right(xs, xs[s] + dur, s)
        if e - s < 1 or len(xs) - e < 2:
            continue
        a, b, c = ys[:s], ys[s:e], ys[e:]
        ma, mb, mc = sum(a) / len(a), sum(b) / len(b), sum(c) / len(c)
        if mb <= ma or mb <= mc:
            continue
        pred = [ma] * s + [mb] * (e - s) + [mc] * (len(ys) - e)
        sse = _trimmed_sse(xs, ys, pred)
        if best is None or sse < best[0]:
            best = (sse, 0.5 * (xs[s - 1] + xs[s]))
    split_on = best[1] if best else ons0
    elev = m2 - m1
    if elev > 0.05:
        rm = [median(lv[max(0, i - 1):i + 2]) for i in range(len(lv))]
        thr = m1 + 0.30 * elev
        persist = m1 + 0.45 * elev
        i0 = bisect.bisect_left(ct, ons0 - 14)
        i1 = bisect.bisect_right(ct, ons0 + 8)
        for i in range(i0, i1):
            if rm[i] <= thr:
                continue
            j8 = bisect.bisect_right(ct, ct[i] + 8, i)
            w = rm[i:j8]
            if w and median(w) > persist:
                if -6 <= ct[i] - split_on <= 2:
                    return ct[i]
                break
    return split_on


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
