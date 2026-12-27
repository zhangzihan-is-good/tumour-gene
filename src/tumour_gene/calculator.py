"""Estimate how many additional patients need gene-pair measurements for a targeted panel study."""
import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtr, stdtrit

DATA = Path(__file__).resolve().parent / "data"
POWER_Z = {0.8: 0.84, 0.9: 1.2815515655446004, 0.95: 1.6448536269514722,
           0.99: 2.3263478740408408}
LEVEL_Z = {0.95: 1.959963984540054, 0.99: 2.5758293035489004}
MAX_COUNT = 2**53 - 1
CASES = {"both_present": "MM", "one_missing": "MU", "both_missing": "UU"}


def _rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


@lru_cache(maxsize=1)
def tables():
    curves, ratios, targets = {}, {}, {}
    for r in _rows("base_curves.csv"):
        key = "|".join(r[k] for k in ("source", "quantity", "case", "cell_type"))
        g = curves.setdefault(key, dict(cohorts=int(r["cohorts"]), u=[], q=[[], [], []]))
        g["u"].append(float(r["inverse_t"]))
        for line, field in zip(g["q"], ("v_q25", "v_median", "v_q75")):
            line.append(float(r[field]))
    for r in _rows("panel_ratios.csv"):
        key = "|".join(r[k] for k in ("source", "quantity", "case"))
        ratios.setdefault(key, []).append([float(r["genes"]), float(r["rho"]),
                                            int(r["cohorts"]), r["size"]])
    for r in _rows("typical_targets.csv"):
        key = r["quantity"] + "|" + r["case"]
        targets.setdefault(key, []).append([float(r["abs_effect"]), float(r["sd1"]),
                                            float(r["sd2"] or 0)])
    return dict(curves=curves, ratios=ratios, targets=targets)


def _integer(x, name, minimum=0):
    if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
            or not minimum <= x <= MAX_COUNT or x != int(x)):
        raise ValueError(f"{name} must be a safe integer from {minimum} to {MAX_COUNT}.")
    return int(x)


def _arms(n, p):
    value = n * p
    first = math.floor(value)
    first += int(value - first >= .5)
    return [first, n - first]


def _allocate(n, p, minima):
    if n < sum(minima):
        return None
    if len(minima) == 1:
        return [n]
    first = min(n - minima[1], max(minima[0], _arms(n, p)[0]))
    return [first, n - first]


def _components(sizes, sds, existing, v, population=None):
    parts = []
    for i, (k, sd, m) in enumerate(zip(sizes, sds, existing)):
        factor = v / k + (1 - v) / (m + k)
        if population is not None:
            factor -= 1 / population[i]
        parts.append(sd * sd * max(0., factor))
    return parts


def _metrics(parts, counts, effect, z, level):
    variance = sum(parts)
    if variance == 0:
        return 0., None if effect is None else float(effect != 0)
    se = math.sqrt(variance)
    df = 1 / sum((part / variance)**2 / (k - 1) for part, k in zip(parts, counts))
    critical = stdtrit(max(1., df), (1 + level) / 2)
    power = None if effect is None else float(ndtr(abs(effect) / se - critical))
    return float((critical + z) * se), power


def _first_design(start, limit, layout, parts, v_range, effect, z, level):
    if effect == 0 or start > limit:
        return math.inf
    target = abs(effect)

    def search(lo, hi):
        last = layout(hi)
        if last is None:
            return math.inf
        low_v, high_v = v_range(lo, hi)
        lower = parts(last, low_v)
        if lo == hi:
            return lo if _metrics(lower, last, effect, z, level)[0] <= target else math.inf
        df = sum(k - 1 for k in last)
        first = layout(lo)
        if first is not None and len(last) == 2 and sum(lower) > 0:
            upper = parts(first, high_v)
            w_min = lower[0] / (lower[0] + upper[1]) if lower[0] else 0.
            w_max = upper[0] / (upper[0] + lower[1]) if lower[1] else 1.
            w = min(w_max, max(w_min, (last[0] - 1) / df))
            df = 1 / (w*w / (last[0] - 1) + (1-w)**2 / (last[1] - 1))
        best = (stdtrit(max(1., df), (1 + level) / 2) + z) * math.sqrt(sum(lower))
        if best > target * (1 + 1e-13):
            return math.inf
        mid = lo + (hi - lo) // 2
        found = search(lo, mid)
        return found if math.isfinite(found) else search(mid + 1, hi)

    lo = start
    while lo <= limit:
        hi = min(limit, max(lo, 2 * lo))
        found = search(lo, hi)
        if math.isfinite(found):
            return found
        lo = hi + 1
    return math.inf


def _required(effect, sds, p, power, level):
    def layout(n):
        counts = [n] if len(sds) == 1 else _arms(n, p)
        return counts if min(counts) >= 2 else None

    return _first_design(2, MAX_COUNT, layout, lambda sizes, v: [s*s/k for s, k in zip(sds, sizes)],
                         lambda lo, hi: (1., 1.), effect, POWER_Z[power], level)


@lru_cache(maxsize=64)
def _typical(quantity, case, share):
    data = tables()["targets"]
    rows = data.get(quantity+"|"+case)
    if rows is None:
        rows = data[quantity+"|MU"] + data[quantity+"|UU"]
    def ratio(row):
        effect, a, b = row
        if effect == 0:
            return math.inf
        if quantity == "c":
            return (a/effect)**2
        return ((a/effect)**2/share + (b/effect)**2/(1-share))
    ordered = sorted(rows, key=ratio)
    return [ordered[math.ceil(q*len(rows))-1] for q in (.25, .5, .75)]


def _training_size(n):
    return n - 1 if n < 12 else .75 * n


def _inverse(n):
    return 1 / _training_size(n)


def _ratio(grid, x):
    right = next((i for i, row in enumerate(grid) if row[0] >= x), len(grid)-1)
    b = grid[right]
    if right == 0 or x >= b[0]:
        return b[1], [[b[3], b[2]]]
    a = grid[right-1]
    f = math.log(x/a[0])/math.log(b[0]/a[0])
    return a[1]+f*(b[1]-a[1]), [[a[3], a[2]], [b[3], b[2]]]


def _segments(knots, values, scale):
    u, scaled = np.asarray(knots), np.asarray(values)*scale
    cut = np.flatnonzero((scaled[:-1] < 1) != (scaled[1:] < 1))
    cross = u[cut]+(u[cut+1]-u[cut])*(1-scaled[cut])/(scaled[cut+1]-scaled[cut])
    return sorted({12, *(math.ceil(4/(3*z)) for z in np.r_[u, cross] if 0 < z < 1/9)})


def minimum_many(requirements, m, knots, values, scale=1., floor=3, *, pilot_n=None, pilot_v=None):
    """First feasible integer for each N, including a possible fold discontinuity."""
    req = np.atleast_1d(np.asarray(requirements, dtype=float))
    result = np.maximum(req, floor)
    active = np.isfinite(req)
    if not np.any(active):
        return result
    if floor == 3:
        direct = active & (req < floor)
        result[direct] = np.maximum(2, req[direct])
        active &= ~direct
    lower = np.maximum(floor, req-m) if math.isfinite(m) else np.full_like(req, floor)
    def passes(n, r):
        u = 1/np.where(n < 12, n-1, .75*n)
        v = np.clip(np.interp(u, knots, values)*scale, 0., 1.)
        if pilot_v is not None:
            v = np.where(n == pilot_n, np.clip(pilot_v, 0., 1.), v)
        ok = n >= v*r if math.isinf(m) else n*((n-r)+m) >= v*m*r
        return np.where(v == 1, n >= r, ok)
    starts = [*range(floor, 12), *_segments(knots, values, scale)]
    for a, b in zip(starts, starts[1:]+[math.inf]):
        idx = np.flatnonzero(active & (lower < b) & (result >= a))
        if not len(idx):
            continue
        r = req[idx]
        left, right = np.maximum(a, lower[idx]), np.minimum(b-1, result[idx])
        first = passes(left, r)
        result[idx[first]] = left[first]
        active[idx[first]] = False
        found = ~first & (right > left) & passes(right, r)
        idx, r, left, right = idx[found], r[found], left[found], right[found]
        while len(idx):
            mid = np.floor(left+(right-left)/2)
            split = (left < mid) & (mid < right)
            if not np.any(split):
                break
            good = passes(mid, r)
            right = np.where(split & good, mid, right)
            left = np.where(split & ~good, mid, left)
        result[idx] = right
        active[idx] = False
        if not np.any(active):
            break
    return result


def _curve_range(knots, values, scale, lo, hi):
    if hi <= 2:
        return 1., 1.
    a, b = sorted((_inverse(max(3, lo)), _inverse(hi)))
    if lo <= 11 and hi >= 12:
        a, b = min(a, .1), max(b, 1/9)
    extremes = [np.interp(a, knots, values), np.interp(b, knots, values)]
    extremes.extend(v for u, v in zip(knots, values) if a < u < b)
    bounds = [min(1., max(0., scale * x)) for x in (min(extremes), max(extremes))]
    if lo <= 2:
        bounds[1] = 1.
    return bounds


def additional_patients(panel_size, existing_patients, quantity, case, effect=None,
                        sd=None, n_req=None, group_share=0.5, cell_type=None, power=0.8,
                        level=0.95, source="panel", pilot_v=None, max_patients=None,
                        existing_groups=None, pilot_n=12, pilot_groups=None):
    """Plan recruitment and check the selected power at integer patient allocations."""
    quantity = "delta" if quantity in ("Δ", "delta") else quantity
    case = CASES.get(case)
    if quantity not in ("c", "delta") or not case or source not in ("panel", "panel+xverse"):
        raise ValueError("Unknown quantity, case or prediction source.")
    if power not in POWER_Z or level not in LEVEL_Z:
        raise ValueError("Unsupported power or interval level.")
    p = float(group_share)
    if not 0 < p < 1:
        raise ValueError("Group 1 share must be strictly between 0 and 1.")
    x = _integer(panel_size, "Panel size", 1)
    m = math.inf if existing_patients in ("unlimited", math.inf) else _integer(existing_patients, "Existing patients")
    if n_req is not None:
        n_req = _integer(n_req, "N_req", 1)
    if max_patients is not None:
        max_patients = _integer(max_patients, "Recruitment cap")
    if effect is not None and not math.isfinite(effect):
        raise ValueError("Effect must be finite.")
    if pilot_v is not None and (not math.isfinite(pilot_v) or pilot_v < 0):
        raise ValueError("Pilot v must be finite and nonnegative.")
    pilot_n = _integer(pilot_n, "Pilot size", 6)
    if pilot_n > 24:
        raise ValueError("Pilot size must be between 6 and 24.")
    if pilot_groups is not None:
        if pilot_v is None or quantity != "delta" or np.shape(pilot_groups) != (2,):
            raise ValueError("pilot_groups requires a contrast, pilot v and two group counts.")
        pilot_groups = [_integer(k, "Pilot group count", 3) for k in pilot_groups]
        if sum(pilot_groups) != pilot_n:
            raise ValueError("The pilot group counts must sum to pilot_n.")
    elif pilot_v is not None and quantity == "delta":
        pilot_groups = _arms(pilot_n, .5)
    sds = None
    if sd is not None:
        sds = [float(v) for v in np.atleast_1d(sd)]
        if quantity == "delta" and len(sds) == 1:
            sds *= 2
        if len(sds) != (1 if quantity == "c" else 2) or any(not math.isfinite(v) or v < 0 for v in sds):
            raise ValueError("Supply nonnegative SDs for the selected quantity.")
    if effect is not None and sds is None and n_req is None:
        raise ValueError("Supply SD with an effect, or supply N_req.")

    notes = []
    if pilot_v is not None and case == "MM":
        raise ValueError("Both genes are measured on the panel; omit pilot_v.")
    if existing_groups is not None:
        if quantity != "delta" or not math.isfinite(m) or np.shape(existing_groups) != (2,):
            raise ValueError("existing_groups requires a contrast and two finite existing counts.")
        existing = [_integer(k, "Existing group count") for k in existing_groups]
        if sum(existing) != m:
            raise ValueError("The existing group counts must sum to existing_patients.")
    elif quantity == "delta":
        existing = _arms(m, p) if math.isfinite(m) else [math.inf, math.inf]
        notes.append("Existing patients are allocated by the planned group share, rounding group 1 to the nearest integer (ties up)." if math.isfinite(m) else "Both groups have unlimited existing patients.")
    else:
        existing = [m]
    if x < 50 or x > 4000:
        notes.append("Panel size is outside 50–4000 genes. The nearest endpoint is used.")
    typical = n_req is None and effect is None
    if typical:
        notes.append("Typical rule-sampled pair from the ten cohorts of the study. Your target may need a different sample size.")
        if case == "MM":
            notes.append("The reference for pairs with both genes on the panel combines rule-sampled pairs with one gene on the panel and pairs with neither gene on the panel.")
        refs = _typical(quantity, case, p)
        k = 1 if quantity == "c" else 2
        requirements = [_required(t[0], t[1:1+k], p, power, level) for t in refs]
        if sds is None:
            sds = refs[1][1:1+k]
    else:
        r = n_req if n_req is not None else _required(effect, sds, p, power, level)
        requirements = [r]*3
    req = requirements[1]
    floor = pilot_n if pilot_v is not None else 3
    if case != "MM" and quantity == "delta":
        minima = [max(lower, 6 - k) for lower, k in zip(pilot_groups or [3, 3], existing)]
        floor = sum(minima)
    donors, used_cell, support, rho = None, None, [], None
    if case == "MM":
        def measured_additions(r):
            if math.isinf(r):
                return math.inf
            desired = [max(2, r)] if quantity == "c" else _allocate(max(12, r), p, [6, 6])
            additions = sum(max(0, k - current) for k, current in zip(desired, existing))
            return math.inf if math.isfinite(m) and m + additions > MAX_COUNT else additions
        sizes = [measured_additions(r) for r in requirements]
    else:
        key = "|".join((source, quantity, case))
        curves = tables()["curves"]
        used_cell = cell_type if cell_type and key+"|"+cell_type in curves else None
        g = curves[key+"|"+(used_cell or "")]
        donors = g["cohorts"]
        rho, support = _ratio(tables()["ratios"][key], x)
        if cell_type and used_cell is None:
            notes.append("Cell-type support is below three cohorts. The pooled curve is used.")
        lines = [g["q"][1]]*3 if typical else g["q"]
        scales, sizes = [], []
        for r, line in zip(requirements, lines):
            scale = rho
            if pilot_v is not None:
                anchor = float(np.interp(_inverse(pilot_n), g["u"], line))
                if anchor <= 0:
                    raise ValueError("The pilot curve has a zero reference anchor.")
                scale = pilot_v/anchor
            scales.append(scale)
            sizes.append(minimum_many(r, m, g["u"], line, scale, floor, pilot_n=pilot_n, pilot_v=pilot_v)[0])
    if pilot_v is not None:
        if pilot_n == 12 and (pilot_groups is None or pilot_groups == [6, 6]):
            notes.append("The total includes 12 fully measured pilot patients (6 per group for Δ).")
        else:
            notes.append(f"The total includes {pilot_n} fully measured pilot patients.")
    if case == "MM":
        minima = [max(2 if quantity == "c" else 6, k) for k in existing]
        start = int(sum(minima) - m) if math.isfinite(m) else 0
    elif quantity == "delta":
        start = floor
    else:
        start = pilot_n if pilot_v is not None else 2
        minima = [start]
    sizes = [max(start, k) for k in sizes]
    n = int(sizes[1]) if math.isfinite(sizes[1]) else math.inf
    bounds = [int(k) if math.isfinite(k) else math.inf for k in (min(sizes), max(sizes))]

    def layout(count):
        if case == "MM":
            if math.isinf(m):
                return [math.inf] * len(existing)
            return _allocate(m + count, p, minima)
        return _allocate(count, p, minima)

    def recruitment(count):
        if quantity != "delta" or not math.isfinite(count):
            return None
        counts = layout(count)
        if counts is None or case != "MM":
            return counts
        if math.isinf(m):
            return _arms(count, p)
        return [k - current for k, current in zip(counts, existing)]

    def v_range(lo, hi):
        if case == "MM":
            return 1., 1.
        if pilot_v is None or not lo <= pilot_n <= hi:
            return _curve_range(g["u"], lines[1], scales[1], lo, hi)
        anchor = min(1., max(0., pilot_v))
        if lo == hi:
            return anchor, anchor
        low, high = _curve_range(g["u"], lines[1], scales[1], lo, hi)
        return min(low, anchor), max(high, anchor)

    target_effect = refs[1][0] if typical else effect
    z = .8416212335729143 if power == .8 else POWER_Z[power]

    def parts(counts, v):
        return _components(counts, sds, existing, v)

    def evaluate(count):
        if count is None or not math.isfinite(count) or sds is None:
            return None, None
        counts = layout(count)
        if counts is None:
            return None, None
        return _metrics(parts(counts, v_range(count, count)[0]), counts, target_effect, z, level)

    checked = None
    if target_effect is not None and sds is not None:
        if case == "MM" and math.isinf(m) and target_effect != 0:
            checked = 0
        else:
            limit = MAX_COUNT - m if case == "MM" and math.isfinite(m) else MAX_COUNT
            checked = _first_design(start, limit, layout, parts, v_range, target_effect, z, level)
    if case != "MM" and quantity == "c" and 2 in (n, checked, max_patients):
        notes.append("At two patients use the measured-only interval. Cross-fitting a missing gene needs at least three measured patients.")
    at_plan, plan_power = evaluate(n)
    if max_patients is not None and case == "MM" and math.isfinite(m):
        _integer(m + max_patients, "Combined patient count")
    at_cap, cap_power = evaluate(max_patients)
    attainable = None
    status = "cannot_estimate" if math.isinf(n) else "planned"
    if checked is not None and checked != n:
        notes.append("The paper count matches the reference variance. The power-checked count uses the actual allocation and its t or Welch critical value.")
    if max_patients is not None:
        if max_patients < start:
            notes.append("The recruitment cap is below the minimum for this analysis.")
        if sds is None:
            notes.append("MDE needs an outcome SD on the effect scale.")
        if checked is not None:
            attainable = checked <= max_patients
            if not attainable:
                status = "not_reachable_within_cap"
                notes.append("The design is not expected to reach the selected power within the cap.")
    if math.isinf(req):
        notes.append("A zero effect or a requirement beyond the safe integer range has no reportable finite paper count.")
    def rounded(value):
        return None if value is None else float(f"{value:.9g}")

    return dict(status=status, N_req=req, n_M=n, paper_rule_n=n, n_range=bounds,
                groups=recruitment(n), existing_groups=existing if quantity == "delta" else None,
                power_checked_n=checked, power_checked_groups=recruitment(checked) if checked is not None else None,
                mde_at_paper_count=rounded(at_plan), power_at_paper_count=rounded(plan_power),
                cap_groups=recruitment(max_patients) if max_patients is not None else None,
                mde_at_cap=rounded(at_cap), power_at_cap=rounded(cap_power),
                MDE=rounded(at_cap), attainable=attainable,
                saved_fraction=1-n/req if math.isfinite(req) else None,
                saved_patients=req-n if math.isfinite(req) else None,
                typical_target=typical, cell_type_used=used_cell, curve_cohorts=donors,
                rho=None if rho is None else float(f"{rho:.12g}"), size_cohorts=support, messages=notes)
