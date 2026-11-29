"""Vibration trend classification and onset estimation (stdlib only).

Reads one JSON line {timestamps, values} per .in file in MAKEFUN_INPUT_DIR
and writes one JSON line {label, onset_time} per matching .out file in
MAKEFUN_OUTPUT_DIR. Labels: sustained_rise, step_stable, spike_recovery,
no_change, insufficient_data.

Method (log space, robust medians): inactive floor readings are cut at an
absolute 0.15 level; rules A/B (count/span) gate insufficient_data; a
positive local level shift gates that a change exists; the onset and the
rise-vs-step choice come from prefix-sum least-squares fits (constant
pre-change plus constant or linear post-change); a spike is an elevation
that recovers toward the earlier baseline.
"""
import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # --- inactive (floor) readings sit below 0.15; the active baseline in
    # --- every observed series is >= ~0.17. Only an all-low series (no
    # --- floor to separate) keeps everything active.
    low = [v < 0.15 for v in vs]
    act = [True] * n if all(low) else [not l for l in low]
    ta = [t for t, a in zip(ts, act) if a]
    va = [v for v, a in zip(vs, act) if a]
    m = len(ta)
    # --- rules A / B: too few active readings, or too short an active span
    if m < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    lv = [math.log(v if v > 0 else 1e-12) for v in va]
    # --- noise scale from residuals around a rolling median ---
    resid = []
    for i in range(m):
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        resid.append(abs(lv[i] - median(lv[lo:hi])))
    noise = max(1.4826 * median(resid), 0.03)
    # --- despike for the least-squares fits: replace a reading that sits
    # --- far (> 8 noise) from its rolling median with that median ---
    fit = list(lv)
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        med = median(lv[lo:hi])
        if abs(lv[i] - med) > 8.0 * noise:
            fit[i] = med
    # --- existence gate: largest UPWARD local shift, next 7 medians vs
    # --- previous 7 medians (all change types in the brief go upward) ---
    best_d = 0.0
    best_k = -1
    for k in range(7, m - 6):
        d = median(lv[k:k + 7]) - median(lv[k - 7:k])
        if d > best_d:
            best_d = d
            best_k = k
    z = best_d / (noise * math.sqrt(2.0 / 7.0)) if best_d else 0.0

    def tail_departure():
        # rule C: clear upward departure only in the last 2..5 active
        # readings, too short to confirm -> insufficient_data
        base2 = median(lv[:-5])
        for j in range(2, 6):
            tail = lv[-j:]
            if all(x - base2 > 2.5 * noise for x in tail):
                mid = 0.5 * (ta[-j - 1] + ta[-j])
                if ta[-1] - mid < 7.0:
                    return True
        return False

    if best_d < 0.12 or z < 4.0:
        if tail_departure():
            return "insufficient_data", None
        return "no_change", None
    # --- prefix sums for O(1) segment SSEs (mean-based, O(m) total) ---
    s1 = [0.0] * (m + 1)
    s2 = [0.0] * (m + 1)
    t1 = [0.0] * (m + 1)
    t2 = [0.0] * (m + 1)
    st = [0.0] * (m + 1)
    for i in range(m):
        s1[i + 1] = s1[i] + fit[i]
        s2[i + 1] = s2[i] + fit[i] * fit[i]
        t1[i + 1] = t1[i] + ta[i]
        t2[i + 1] = t2[i] + ta[i] * ta[i]
        st[i + 1] = st[i] + ta[i] * fit[i]

    def sse_mean(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = s1[b] - s1[a]
        q = s2[b] - s2[a]
        return q - s * s / cnt

    def sse_lin(a, b):
        cnt = b - a
        if cnt <= 1:
            return 0.0
        s = s1[b] - s1[a]
        q = s2[b] - s2[a]
        t = t1[b] - t1[a]
        tt = t2[b] - t2[a]
        sxx = tt - t * t / cnt
        if sxx <= 0:
            return sse_mean(a, b)
        slope = (cnt * (st[b] - st[a]) - s * t) / (cnt * tt - t * t)
        return max(0.0, q - s * s / cnt - slope * slope * sxx)

    def confirmable(j):
        return (j >= 6 and ta[j - 1] - ta[0] >= 10.0
                and m - j >= 7 and ta[-1] - ta[j] >= 14.0)

    j_step = -1
    j_rise = -1
    best_step = None
    best_rise = None
    for j in range(1, m):
        if not confirmable(j):
            continue
        ss = sse_mean(0, j) + sse_mean(j, m)
        if best_step is None or ss < best_step:
            best_step = ss
            j_step = j
        rs = sse_mean(0, j) + sse_lin(j, m)
        if best_rise is None or rs < best_rise:
            best_rise = rs
            j_rise = j
    if j_step < 0:
        return "insufficient_data", None

    def rise_slope(j):
        cnt = m - j
        if cnt <= 1:
            return 0.0
        s = s1[m] - s1[j]
        t = t1[m] - t1[j]
        tt = t2[m] - t2[j]
        den = cnt * tt - t * t
        if den <= 0:
            return 0.0
        return (cnt * (st[m] - st[j]) - s * t) / den

    def crossing_onset(shift_days=0):
        # A rise starts gradually, so least-squares onsets land early
        # (hinge) or late (two lines). Instead: take the level just
        # before the steepest region, and find the last time the
        # trailing median sat below 5% above that level.
        t_star = ta[best_k]
        lo = t_star - 30.0 - shift_days
        hi = t_star - 12.0 - shift_days
        pre = [lv[i] for i in range(m) if lo <= ta[i] <= hi]
        pre_level = median(pre) if len(pre) >= 5 else median(lv[:7])
        thr = pre_level + math.log(1.05)
        j = best_k
        while j > 0 and sm[j] >= thr:
            j -= 1
        if j <= 0 or sm[best_k] < thr:
            return -1, pre_level
        return j, pre_level

    # trailing-5 median of log values, shared by the crossing scans
    sm = []
    for i in range(m):
        sm.append(median(lv[max(0, i - 4):i + 1]))

    # --- a rise fits far better than any flat post-change level, and its
    # --- post-change slope is positive and material ---
    sl = rise_slope(j_rise) if j_rise >= 0 else 0.0
    if (best_rise is not None and best_step > 1e-12
            and best_rise < 0.85 * best_step and sl > 0.0
            and sl * (ta[-1] - ta[j_rise]) > 0.3):
        # If the pre window sat inside the rise (steepest point far
        # after onset), its level is inflated and the crossing lands
        # late: shift the window back until the level just before the
        # crossing agrees with the window level.
        j_on = -1
        shift = 0
        for _ in range(4):
            j_c, pre_level = crossing_onset(shift)
            if j_c < 0:
                break
            j_on = j_c
            onset_c = 0.5 * (ta[j_c - 1] + ta[j_c])
            before = [lv[i] for i in range(m)
                      if onset_c - 15.0 <= ta[i] <= onset_c - 2.0]
            level_before = median(before) if before else pre_level
            if pre_level - level_before < math.log(1.3):
                break
            shift += 20
        if j_on < 0 or not confirmable(j_on):
            j_on = j_rise
        onset = 0.5 * (ta[j_on - 1] + ta[j_on])
        return "sustained_rise", onset
    # --- step / spike: onset at the largest upward local shift ---
    j_on = best_k
    if not confirmable(j_on):
        j_on = j_step
    onset = 0.5 * (ta[j_on - 1] + ta[j_on])
    pre_level = median(lv[:j_on])
    post = lv[j_on:]
    half = max(1, len(post) // 2)
    early_post = median(post[:half])
    late_post = median(post[half:])
    rise = early_post - pre_level
    # --- spike: elevation then recovery toward the earlier baseline ---
    if late_post - pre_level < 0.5 * rise:
        elev = [i for i, x in enumerate(lv) if x - pre_level > 2.5 * noise]
        elev = [i for i in elev if i >= j_on]
        if elev and ta[elev[-1]] - ta[elev[0]] >= 3.0 and len(elev) >= 4:
            return "spike_recovery", onset
        return "no_change", None
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
