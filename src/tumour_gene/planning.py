from collections.abc import Mapping
from math import isqrt

import numpy as np
import pandas as pd
from scipy.special import ndtri, stdtrit

from .intervals import _arms, _blocks, _mask, _matrix, _posterior, _predictions


def _moments(values, mask):
    count = mask.sum(axis=1)
    mean = np.where(mask, values, 0).sum(axis=1) / np.maximum(count, 1)
    first = values[np.arange(len(values)), mask.argmax(axis=1)]
    shifted = np.where(mask, values - first[:, None], 0)
    offset = shifted.sum(axis=1) / np.maximum(count, 1)
    centered = np.where(mask, shifted - offset[:, None], 0)
    variance = (centered**2).sum(axis=1) / np.maximum(count - 1, 1)
    return count, mean, np.where(count >= 2, variance, np.nan)


def _requirement(moments, effect):
    n1, mean1, s1 = moments[0]
    two_groups = len(moments) == 2
    if two_groups:
        n2, mean2, s2 = moments[1]
        p = n1 / np.maximum(n1 + n2, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            coefficient = s1 / p + s2 / (1 - p)
            slack = 2 / np.minimum(p, 1 - p)
        minimum, theta = 4, mean1 - mean2
    else:
        coefficient, slack = s1, np.zeros_like(s1)
        minimum, theta = 2, mean1
    if effect is not None:
        theta = np.broadcast_to(np.asarray(effect, dtype=float), s1.shape)
    valid = np.isfinite(coefficient) & np.isfinite(theta)
    result = np.full(len(theta), np.nan)
    result[valid & (theta == 0)] = np.inf
    result[valid & (theta != 0) & (coefficient == 0)] = minimum
    rows = np.flatnonzero(valid & (theta != 0) & (coefficient > 0))
    z80 = ndtri(.8)
    with np.errstate(under="ignore", over="ignore", divide="ignore"):
        normal = ((ndtri(.975) + z80) * np.sqrt(coefficient[rows]) / np.abs(theta[rows]))**2
    finite = np.isfinite(normal)
    result[rows[~finite]] = np.inf
    rows, normal = rows[finite], normal[finite]
    total = np.maximum(minimum, np.floor(normal - slack[rows] - 2 - 8 * np.spacing(normal)))
    while len(rows):
        if two_groups:
            denom = n1[rows] + n2[rows]
            arm = np.floor((2 * total * n1[rows] + denom) / (2 * denom))
            arm = np.clip(arm, 2, total - 2)
            other = total - arm
            variance = s1[rows] / arm + s2[rows] / other
            weight = (s1[rows] / arm) / variance
            df = 1 / (weight**2 / (arm - 1) + (1 - weight)**2 / (other - 1))
        else:
            variance, df = s1[rows] / total, total - 1
        reached = np.abs(theta[rows]) >= (stdtrit(df, .975) + z80) * np.sqrt(variance)
        result[rows[reached]] = total[reached]
        rows, total = rows[~reached], total[~reached]
        total = np.maximum(total + 1, np.nextafter(total, np.inf))
    return result


def requirement(y, eligible, *, groups=None, contrast=None, effect=None):
    y = _matrix(y)
    eligible = _mask(eligible, y.shape)
    arms = _arms(y.shape[1], groups, contrast)
    return _requirement([_moments(y, eligible & arm) for arm in arms], effect)


def _variance_ratio(outcomes, residuals):
    denominator, numerator = sum(outcomes), sum(residuals)
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan),
                     where=np.isfinite(denominator) & (denominator > 0))


def unexplained(y, f, eligible, *, groups=None, contrast=None):
    y = _matrix(y)
    residual = y - _predictions(f, y.shape)
    eligible = _mask(eligible, y.shape)
    outcomes, residuals = [], []
    for arm in _arms(y.shape[1], groups, contrast):
        count, _, s2 = _moments(y, eligible & arm)
        _, _, r2 = _moments(residual, eligible & arm)
        weight = np.maximum(count, 1)
        outcomes.append(s2 / weight)
        residuals.append(r2 / weight)
    return _variance_ratio(outcomes, residuals)


def _additional(need, ratio, existing):
    need, ratio = np.broadcast_arrays(need, ratio)
    result = need.copy()
    if existing == 0:
        return result
    active = np.isfinite(need) & (ratio >= 0) & (ratio < 1)
    zero = active & (ratio == 0)
    result[zero] = np.maximum(0, need[zero] - existing)
    use = active & (ratio > 0)
    n, v = need[use], ratio[use]
    if np.isinf(existing):
        root = v * n
    else:
        gap = n - existing
        diag = np.hypot(gap, 2 * np.sqrt(existing) * np.sqrt(v) * np.sqrt(n))
        root = (gap + diag) / 2
        below = gap < 0
        root[below] = (2 * existing * n[below] / (diag[below] - gap[below])) * v[below]
    count = np.ceil(root)
    near = np.isfinite(root) & (np.abs(root - np.rint(root)) <= 8 * np.spacing(root))
    for i in np.flatnonzero(near):
        a, b = float(v[i]).as_integer_ratio()
        patients = int(n[i])
        if np.isinf(existing):
            count[i] = (a * patients + b - 1) // b
        else:
            m = int(existing)
            discriminant = (b * (m - patients))**2 + 4 * b * m * a * patients
            k = (b * (patients - m) + isqrt(discriminant)) // (2 * b)
            count[i] = k + int(b * k * (k + m - patients) < m * a * patients)
    result[use] = count
    return result


def additional(N_req, v, M, *, both_on_panel=False):
    need = np.asarray(N_req, dtype=float)
    M = float(M)
    if M < 0 or (not np.isposinf(M) and not M.is_integer()):
        raise ValueError("M must be a nonnegative integer or infinity")
    if (need < 0).any() or np.any(np.isfinite(need) & (need != np.floor(need))):
        raise ValueError("N_req must contain nonnegative integer requirements, infinity or NaN")
    if isinstance(v, Mapping):
        if set(v) - {12, 6, 3}:
            raise ValueError("training sizes must be 12, 6 or 3")
        sizes = [size for size in (12, 6, 3) if size in v]
        need, *ratios = np.broadcast_arrays(need, *[np.asarray(v[s], float) for s in sizes])
        fit = np.zeros(need.shape, dtype=int)
        result = need.copy()
        for size, ratio in zip(sizes, ratios):
            use = np.isfinite(ratio) & (ratio >= 0) & ((fit == 0) | (result < fit))
            result[use] = _additional(need[use], ratio[use], M)
            fit[use] = size
    else:
        result = _additional(need, np.asarray(v, dtype=float), M)
    with np.errstate(invalid="ignore"):
        direct = np.where(np.isposinf(need), np.inf, np.maximum(0, need - M))
    return np.where(both_on_panel, direct, result)


def pilot_plan(y, f, eligible, effect, M, *, pool_labels, gene_pairs, groups=None,
               contrast=None, both_on_panel=False):
    y = _matrix(y)
    f = _predictions(f, y.shape)
    eligible = _mask(eligible, y.shape)
    arms = _arms(y.shape[1], groups, contrast)
    blocks = list(_blocks(pool_labels, gene_pairs, len(y)))
    moments, outcomes, residuals = [], [], []
    for arm in arms:
        count, mean, variance = _moments(y, eligible & arm)
        _, _, residual = _moments(y - f, eligible & arm)
        moments.append((count, mean, variance))
        df = np.maximum(count.astype(float) - 1, 0)
        weight = np.maximum(count, 1) if contrast is not None else 1
        for raw, parts in ((variance, outcomes), (residual, residuals)):
            pooled = raw.copy()
            for rows, codes in blocks:
                post, _ = _posterior(raw[rows], df[rows], codes)
                valid = np.isfinite(raw[rows]) & (raw[rows] > 0)
                pooled[rows] = np.where(valid, post, raw[rows])
            parts.append(pooled / weight)
    need = _requirement(moments, effect)
    raw_ratio = _variance_ratio(outcomes, residuals)
    ratio = np.where(np.isfinite(raw_ratio), np.minimum(raw_ratio, 1), 1.)
    planned = additional(need, ratio, M, both_on_panel=both_on_panel)
    return pd.DataFrame({"N_req": need, "v": np.where(np.isfinite(need), ratio, np.nan),
                         "n_additional": planned})
