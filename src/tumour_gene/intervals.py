from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma
from scipy.stats import t


def _matrix(values):
    y = np.asarray(values, dtype=float)
    if y.ndim != 2 or not all(y.shape):
        raise ValueError("expected a nonempty target by patient matrix")
    return y


def _predictions(f, shape):
    if f is None:
        return np.full(shape, np.nan)
    f = np.asarray(f, dtype=float)
    if f.shape != shape or np.isinf(f).any():
        raise ValueError("predictions must match the outcome matrix; use NaN for missing values")
    return f


def _mask(values, shape):
    mask = np.asarray(values)
    if mask.shape not in ((shape[1],), shape) or mask.dtype.kind != "b":
        raise ValueError("expected a Boolean patient or target by patient mask")
    return np.broadcast_to(mask, shape)


def _arms(n_patients, groups, contrast):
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
        pairs.append(tuple(sorted(map(str, pair))))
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


def _group(y, f, eligible, measured, codes, pooled):
    n_targets = len(y)
    population = eligible.sum(axis=1)
    n = (eligible & measured).sum(axis=1)
    center = np.full(n_targets, np.nan)
    s2 = np.full(n_targets, np.nan)
    patterns, inverse = np.unique(eligible, axis=0, return_inverse=True)
    for i, pattern in enumerate(patterns):
        rows = np.flatnonzero(inverse == i)
        seen = measured & pattern
        if seen.any():
            observed = y[np.ix_(rows, seen)]
            prediction = f[np.ix_(rows, seen)]
            center[rows] = (observed.mean(axis=1) + f[np.ix_(rows, pattern)].mean(axis=1)
                            - prediction.mean(axis=1))
            if seen.sum() >= 2:
                s2[rows] = (observed - prediction).var(axis=1, ddof=1)
    valid = ((population >= 6) & (n >= 2) & (population - n >= 2)
             & np.isfinite(center) & np.isfinite(s2) & (s2 > 0))
    df = n.astype(float) - 1
    if pooled:
        s2, df = _posterior(s2, df, codes)
    variance = (1 - n / np.maximum(population, 1)) * s2 / np.maximum(n - 1, 1)
    return center, variance, df, valid


def _interval(y, f, eligible, measured, arms, codes, pooled):
    parts = [_group(y, f, eligible & arm, measured, codes, pooled) for arm in arms]
    point, variance, df, valid = parts[0]
    if len(parts) == 2:
        second, other_variance, other_df, other_valid = parts[1]
        point = point - second
        total = variance + other_variance
        with np.errstate(invalid="ignore", divide="ignore"):
            df = total**2 / (variance**2 / df + other_variance**2 / other_df)
        variance = total
        valid = valid & other_valid
    valid &= (variance > 0) & np.isfinite(variance) & (df > 0) & np.isfinite(df)
    half = t.ppf(.975, np.where(valid, df, 1)) * np.sqrt(np.where(valid, variance, np.nan))
    return np.column_stack((np.where(valid, point, np.nan), point - half, point + half,
                            np.where(valid, df, np.nan)))


def prediction_intervals(y, f, eligible, measured, *, pool_labels, gene_pairs,
                         groups=None, contrast=None, pooled=True):
    y = _matrix(y)
    f = _predictions(f, y.shape)
    eligible, measured = _mask(eligible, y.shape), _mask(measured, y.shape)
    if (measured & ~eligible).any():
        raise ValueError("a measured patient is outside the target's eligible population")
    arms = _arms(y.shape[1], groups, contrast)
    has_prediction = ~np.isnan(f).all(axis=1)
    values = np.full((len(y), 4), np.nan)
    for rows, codes in _blocks(pool_labels, gene_pairs, len(y), measured):
        selected = measured[rows[0]]
        for use_prediction in np.unique(has_prediction[rows]):
            predictions = f[rows] if use_prediction else np.zeros((len(rows), y.shape[1]))
            bounds = _interval(y[rows], predictions, eligible[rows], selected, arms, codes, pooled)
            take = has_prediction[rows] == use_prediction
            values[rows[take]] = bounds[take]
    result = pd.DataFrame(values, columns=["estimate", "lower", "upper", "df"])
    result["used_prediction"] = has_prediction
    result["excludes_zero"] = (result.lower > 0) | (result.upper < 0)
    return result
