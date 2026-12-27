import math

import numpy as np
import pandas as pd
from scipy.special import stdtrit

from .calculator import (
    MAX_COUNT, POWER_Z, _allocate, _components, _first_design, _integer,
    _metrics, _required, minimum_many,
)


def next_step(interval, *, effect=None, power=.8, max_patients=None):
    """Interpret one interval and plan further recruitment within its eligible population."""
    if isinstance(interval, pd.DataFrame):
        if len(interval) != 1:
            raise ValueError("select a single target with intervals.iloc[i]")
        interval = interval.iloc[0]
    if power not in POWER_Z:
        raise ValueError("power must be 0.80, 0.90, 0.95 or 0.99")
    if effect is not None and not math.isfinite(effect):
        raise ValueError("effect must be finite")
    if max_patients is not None:
        max_patients = _integer(max_patients, "Recruitment cap")
    n, m = int(interval["n"]), int(interval["M"])
    counts, existing = interval["group_n"], interval["group_M"]
    population = interval["group_N"] if interval["finite_cohort"] else None
    remaining = ([N - k - M for N, k, M in zip(population, counts, existing)]
                 if population is not None else None)
    level = interval["level"]
    messages = []
    result = dict(status="no_interval", direction="none", n=n, M=m, N_req=None,
                  group_remaining=remaining, cohort_remaining=sum(remaining) if remaining is not None else None,
                  paper_rule_n=None, power_checked_n=None, n_total=None, n_more=None, group_more=None,
                  current_mde=None, MDE=None, prospective_mde_at_current_n=None,
                  prospective_method=None, v_used=None, effect=None, messages=messages)
    if interval["reason"]:
        messages.append(interval["reason"])
        return result
    se = interval["se"]
    current = (stdtrit(interval["df"], (1 + level) / 2) + POWER_Z[power]) * se if se else 0.
    result.update(current_mde=current, MDE=current)
    if interval["excludes_zero"]:
        result.update(status="conclusion", direction=interval["conclusion"], n_total=n,
                      n_more=0, group_more=[0] * len(counts))
        messages.append(f"For a single prespecified, valid equal-tailed {level:.0%} interval, "
                        f"the probability of issuing a wrong-direction conclusion is at most "
                        f"{(1-level)/2:.1%} over repeated studies.")
        return result
    raw_v = interval["v_study"]
    if effect is None:
        effect = abs(interval["estimate"])
        messages.append("The observed absolute estimate is an exploratory planning effect.")
        if effect <= 1e-12:
            result.update(status="cannot_estimate", effect=effect)
            messages.append("The observed effect is close to zero. Supply a meaningful target effect.")
            return result
    result["effect"] = abs(effect)
    if effect == 0 or not np.isfinite(raw_v):
        result["status"] = "cannot_estimate"
        messages.append("Planning requires a nonzero target effect and an estimable variance ratio.")
        return result
    sds = np.atleast_1d(interval["s_Y"]).tolist()
    p = interval["group_share"] if len(sds) == 2 else .5
    v = float(np.clip(raw_v, 0, 1)) if interval["used_prediction"] else 1.
    result.update(v_used=v, prospective_method="measured_only" if v == 1 else "fixed_prediction_ratio")
    messages.append("Prospective planning holds the clipped variance ratio fixed and uses the planned group share for further recruitment.")
    if v == 1 and interval["used_prediction"]:
        messages.append("Prospective planning uses measured patients alone. Switching estimators after seeing the interval changes the conditions for inference.")

    def parts(sizes, ratio):
        return _components(sizes, sds, existing, ratio, population)

    z = .8416212335729143 if power == .8 else POWER_Z[power]
    result["prospective_mde_at_current_n"] = _metrics(parts(counts, v), counts, effect, z, level)[0]
    need = _required(effect, sds, p, power, level)
    result["N_req"] = need
    minimum = [max(k, 3 if len(counts) == 2 else 2) for k in counts]
    start = sum(minimum)
    paper = minimum_many(need, m, [0.], [v], floor=max(3, start))[0]
    result["paper_rule_n"] = max(start, int(paper)) if np.isfinite(paper) else math.inf
    if population is not None:
        messages.append("The paper count assumes an unlimited population. The recruitment check uses finite-population variances and the remaining eligible patients in each group.")
    def layout(total):
        lower = list(minimum)
        if remaining is not None:
            capacity = [k + left for k, left in zip(counts, remaining)]
            if any(k > cap for k, cap in zip(lower, capacity)) or total > sum(capacity):
                return None
            if len(lower) == 2:
                lower = [max(k, total - other) for k, other in zip(lower, reversed(capacity))]
        return _allocate(total, p, lower)

    limit = n + sum(remaining) if remaining is not None else MAX_COUNT
    total = _first_design(start, limit, layout, parts, lambda lo, hi: (v, v), effect, z, level)
    if not math.isfinite(total):
        if remaining is not None:
            result["status"] = "not_reachable_within_cohort"
            messages.append("The remaining eligible patients are insufficient for the selected power within this cohort.")
        else:
            result["status"] = "not_reachable_within_cap" if max_patients is not None else "cannot_estimate"
            messages.append("The selected power requires a count beyond the safe integer range.")
        return result
    more = [k - now for k, now in zip(layout(total), counts)]
    result.update(power_checked_n=total, n_total=total, n_more=total-n, group_more=more)
    if result["paper_rule_n"] != total:
        messages.append("The paper count matches the reference variance. The power check uses the prospective allocation and its t or Welch critical value.")
    if max_patients is not None and total > max_patients:
        result["status"] = "not_reachable_within_cap"
        messages.append("The design is not expected to reach the selected power within the cap.")
    elif total > n:
        result["status"] = "add_patients"
    else:
        result["status"] = "planned_count_reached"
    if total > n:
        messages.append("Repeated looks at accumulating data require a sequential design to retain the single-look error guarantee.")
    return result
