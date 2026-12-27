from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma
from scipy.stats import t


from ._axes import identifiers, patient_axes
from .calculator import _integer


def _matrix(values):
    y = np.asarray(values, dtype=float)
    if y.ndim == 1:
        y = y[None, :]
    if y.ndim != 2 or not all(y.shape):
        raise ValueError("expected a nonempty target by patient matrix")
    return y


def _predictions(f, shape):
    if f is None:
        return np.full(shape, np.nan)
    f = _matrix(f)
    if f.shape != shape or np.isinf(f).any():
        raise ValueError("predictions must match the outcome matrix; use NaN for missing values")
    return f


def _mask(values, shape):
    mask = np.asarray(values)
    if mask.shape not in ((shape[1],), shape) or mask.dtype.kind != "b":
        raise ValueError("expected a Boolean patient or target by patient mask")
    return np.broadcast_to(mask, shape)


def _arms(n_patients, groups, contrast):
    if (groups is None) != (contrast is None):
        raise ValueError("supply groups and the ordered contrast together, or omit both")
    if contrast is None:
        return [np.ones(n_patients, dtype=bool)]
    groups = np.asarray(groups)
    if groups.shape != (n_patients,) or len(contrast) != 2 or contrast[0] == contrast[1]:
        raise ValueError("supply one group per patient and two distinct ordered group labels")
    return [groups == level for level in contrast]


def _blocks(pool_labels, gene_pairs, n_targets, measured=None):
    if len(pool_labels) != n_targets or len(gene_pairs) != n_targets:
        raise ValueError("supply a pool label and a gene pair for each target")
    blocks = defaultdict(list)
    pairs = []
    for i, (label, pair) in enumerate(zip(pool_labels, gene_pairs)):
        if isinstance(pair, str) or len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("each target requires two distinct gene names")
        pairs.append(tuple(sorted(identifiers(pair, "gene_pairs"))))
        mask_key = None if measured is None else measured[i].tobytes()
        blocks[label, mask_key].append(i)
    for indices in blocks.values():
        lookup = {}
        codes = [lookup.setdefault(pairs[i], len(lookup)) for i in indices]
        yield np.asarray(indices), np.asarray(codes)


def _prior(variances, df):
    usable = np.isfinite(variances) & (variances > 0) & np.isfinite(df) & (df > 0)
    count = usable.sum(axis=1)
    divisor = np.maximum(count, 1)
    half_df = np.where(usable, df, 1) / 2
    logs = np.log(np.where(usable, variances, 1)) - digamma(half_df) + np.log(half_df)
    mean = np.where(usable, logs, 0).sum(axis=1) / divisor
    deviations = np.where(usable, (logs - mean[:, None]) ** 2, 0)
    excess = deviations.sum(axis=1) / np.maximum(count - 1, 1)
    excess -= np.where(usable, polygamma(1, half_df), 0).sum(axis=1) / divisor
    d0 = np.where(count >= 3, 1e6, 0.)
    invert = (count >= 3) & (excess > 1e-8)
    target = excess[invert]
    low = np.full_like(target, 1e-8)
    high = np.maximum(1., 2 / target + 2)
    for _ in range(50):
        mid = (low + high) / 2
        larger = polygamma(1, mid) > target
        low = np.where(larger, mid, low)
        high = np.where(larger, high, mid)
    d0[invert] = np.minimum(low + high, 1e6)
    active = d0 > 0
    mean[active] += digamma(d0[active] / 2) - np.log(d0[active] / 2)
    return d0, np.exp(np.clip(mean, -700, 700))


def _posterior(s2, df, pair_codes):
    post, post_df = np.full_like(s2, np.nan), np.full_like(s2, np.nan)
    pairs = np.unique(pair_codes)
    for start in range(0, len(pairs), 32):
        held = pairs[start:start + 32, None] == pair_codes
        priors = _prior(np.where(held, np.nan, s2), df)
        for matches, d0, scale in zip(held, *priors):
            total = df[matches] + d0
            with np.errstate(invalid="ignore", divide="ignore"):
                post[matches] = (d0 * scale + df[matches] * s2[matches]) / total
            post_df[matches] = total
    return post, post_df



def _population_sizes(size, enrolled):
    if size is None:
        return np.full(enrolled.shape, np.inf)
    raw = np.asarray(size, dtype=object)
    sizes = np.array([_integer(k, "Population size") for k in raw.flat], dtype=float).reshape(raw.shape)
    n_targets, n_arms = enrolled.shape
    if sizes.ndim == 0 and n_arms == 2:
        if not np.all(enrolled.sum(axis=1) == sizes):
            raise ValueError("supply population_size=(N1, N2) for a larger contrast population")
        sizes = enrolled
    elif sizes.shape == (n_targets,) and n_arms == 1:
        sizes = sizes[:, None]
    sizes = np.broadcast_to(sizes, enrolled.shape)
    if (not np.isfinite(sizes).all() or (sizes != np.floor(sizes)).any()
            or (sizes < enrolled).any()):
        raise ValueError("each population size must be an integer covering its enrolled patients")
    return sizes


def _variance_ratio(outcome, residual, shares):
    if not np.all(np.asarray(shares) > 0):
        return np.nan
    denominator = np.sum(np.asarray(outcome) / shares)
    if denominator > 0:
        return float(np.sum(np.asarray(residual) / shares) / denominator)
    return np.nan


def _group_statistics(y, f, included, measured, predicted):
    rows = []
    for yi, fi, keep, seen, use in zip(y, f, included, measured, predicted):
        values = yi[seen]
        errors = values - fi[seen] if use else values
        n = len(values)
        center = errors.mean() if n else np.nan
        if use:
            center += fi[keep].mean()
        outcome = values.var(ddof=1) if n >= 2 else np.nan
        residual = errors.var(ddof=1) if n >= 2 else np.nan
        rows.append((n, center, outcome, residual))
    return pd.DataFrame(rows, columns=["n", "center", "outcome", "residual"])


def _row_result(parts, enrolled, population, predicted, group_share, level, contrast):
    counts = tuple(int(part.n) for part in parts)
    outcome = np.array([part.outcome for part in parts])
    errors = np.array([part.residual for part in parts])
    n = sum(counts)
    share = None
    shares = np.ones(1)
    if len(parts) == 2:
        frame = population if np.isfinite(population).all() else enrolled
        share = group_share
        if share is None:
            share = frame[0] / frame.sum() if frame.sum() else np.nan
        shares = np.array([share, 1 - share])
    sds = np.sqrt(outcome)
    result = dict(estimate=np.nan, lower=np.nan, upper=np.nan, se=np.nan, df=np.nan,
                  used_prediction=bool(predicted), conclusion="none", excludes_zero=False,
                  v_study=_variance_ratio(outcome, errors, shares),
                  s_Y=sds[0] if len(parts) == 1 else tuple(sds), n=n, M=int(enrolled.sum())-n,
                  finite_cohort=bool(np.isfinite(population).all()),
                  group_N=tuple(int(k) if np.isfinite(k) else np.inf for k in population),
                  group_M=tuple(int(k)-j for k, j in zip(enrolled, counts)), group_n=counts,
                  group_share=share, level=level, reason="")
    for i, part in enumerate(parts):
        label = "The target" if contrast is None else f"Group {contrast[i]!r}"
        eligible = population[i] if np.isfinite(population[i]) else enrolled[i]
        if contrast is not None and eligible < 6:
            result["reason"] = f"{label} has fewer than six eligible patients."
            return result
        if part.n < 2 and not (part.n == eligible == 1 and np.isfinite(population[i])):
            result["reason"] = f"{label} needs at least two eligible measured patients."
            return result
        if not np.isfinite(part.center) or not np.isfinite(part.variance):
            result["reason"] = f"{label} needs finite outcomes for all eligible measured patients."
            return result
    center = parts[0].center
    variance = sum(part.variance for part in parts)
    df = parts[0].df
    if len(parts) == 2:
        center -= parts[1].center
        if variance > 0:
            df = 1 / sum((part.variance / variance)**2 / part.df for part in parts if part.variance > 0)
        else:
            df = min(part.df for part in parts)
    df = np.inf if variance == 0 and all(k == N for k, N in zip(counts, population)) else df
    half = t.ppf((1 + level) / 2, df) * np.sqrt(variance) if variance else 0.
    lower, upper = center - half, center + half
    direction = "positive" if lower > 0 else "negative" if upper < 0 else "none"
    result.update(estimate=center, lower=lower, upper=upper, se=np.sqrt(variance), df=df,
                  conclusion=direction, excludes_zero=direction != "none")
    return result


def prediction_intervals(y, f, eligible, measured, *, groups=None, contrast=None, level=.95,
                         population_size=None, pooled=False, pool_labels=None, gene_pairs=None,
                         group_share=None):
    """Estimate a mean or ordered group difference and its two-sided patient interval."""
    if level not in (.95, .99):
        raise ValueError("level must be 0.95 or 0.99")
    if group_share is not None and (contrast is None or not 0 < group_share < 1):
        raise ValueError("group_share requires a contrast and a fraction strictly between 0 and 1")
    if pooled and (pool_labels is None or gene_pairs is None):
        raise ValueError("pooling requires a stratum label and a gene pair for each target")
    target_metadata = [pool_labels, gene_pairs]
    if isinstance(population_size, pd.DataFrame):
        target_metadata.append(population_size)
        if contrast is not None and list(population_size.columns) != list(contrast):
            raise ValueError("reorder population_size columns to match the ordered contrast")
    elif isinstance(population_size, pd.Series):
        if contrast is None:
            target_metadata.append(population_size)
        elif list(population_size.index) != list(contrast):
            raise ValueError("reorder population_size to match the ordered contrast")
    target_index = patient_axes(y, f, eligible, measured, groups, target_values=target_metadata)
    if isinstance(gene_pairs, pd.DataFrame):
        gene_pairs = gene_pairs.to_numpy()
    y = _matrix(y)
    f = _predictions(f, y.shape)
    eligible = _mask(eligible, y.shape)
    measured = eligible & _mask(measured, y.shape)
    arms = _arms(y.shape[1], groups, contrast)
    included = eligible & np.logical_or.reduce(arms)
    predicted = included.any(axis=1) & np.all(~included | np.isfinite(f), axis=1)
    enrolled = np.column_stack([(eligible & arm).sum(axis=1) for arm in arms])
    population = _population_sizes(population_size, enrolled)
    tables = []
    for i, arm in enumerate(arms):
        seen = measured & arm
        stats = _group_statistics(y, f, eligible & arm, seen, predicted)
        n = stats.n.to_numpy()
        df = n.astype(float) - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            total = enrolled[:, i]
            a = 1 / total - 1 / population[:, i]
            b = 1 / n - 1 / total
            factor = a + b
            outcome = stats.outcome.to_numpy()
            variance = np.where(predicted, a * outcome + b * stats.residual.to_numpy(),
                                (1 / n - 1 / population[:, i]) * outcome)
            raw = np.divide(variance, factor, out=np.full_like(variance, np.nan),
                            where=predicted & (factor > 0) & (n >= 2))
        if pooled:
            for rows, codes in _blocks(pool_labels, gene_pairs, len(stats), seen):
                keep = np.isfinite(raw[rows])
                if keep.any():
                    selected = rows[keep]
                    post, strength = _posterior(raw[selected], df[selected], codes[keep])
                    variance[selected] = factor[selected] * post
                    df[selected] = strength
        census = (n > 0) & (n == population[:, i])
        stats.loc[census, "center"] = [y[j, seen[j]].mean() for j in np.flatnonzero(census)]
        stats["variance"] = np.where(census, 0., variance)
        stats["df"] = df
        tables.append(stats.itertuples(index=False))
    return pd.DataFrame([_row_result(parts, enrolled[i], population[i], predicted[i],
                                     group_share, level, contrast)
                         for i, parts in enumerate(zip(*tables))], index=target_index)
