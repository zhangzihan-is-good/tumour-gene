import numpy as np

from ._axes import patient_axes
from .calculator import _training_size
from .intervals import _arms, _variance_ratio


def pilot_v(y, f, *, groups=None, contrast=None, group_share=None):
    """Return one target's held-out variance ratio and nominal training size for 6–24 patients."""
    patient_axes(y, f, groups)
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    if y.ndim == 2 and y.shape[0] == 1:
        y = y[0]
    if f.ndim == 2 and f.shape[0] == 1:
        f = f[0]
    if y.ndim != 1 or not 6 <= y.size <= 24 or f.shape != y.shape or not (np.isfinite(y) & np.isfinite(f)).all():
        raise ValueError("supply measured outcomes and held-out predictions for 6–24 eligible patients")
    arms = _arms(y.size, groups, contrast)
    shares = np.ones(1)
    if contrast is not None:
        if any(arm.sum() < 3 for arm in arms) or not np.logical_or(*arms).all():
            raise ValueError("each pilot patient must be in the contrast, with at least three in each group")
        p = .5 if group_share is None else group_share
        if not 0 < p < 1:
            raise ValueError("group_share must lie strictly between 0 and 1")
        shares = np.array([p, 1 - p])
    elif group_share is not None:
        raise ValueError("group_share requires a contrast")
    outcome = [y[arm].var(ddof=1) for arm in arms]
    residual = [(y[arm] - f[arm]).var(ddof=1) for arm in arms]
    ratio = _variance_ratio(outcome, residual, shares)
    if not np.isfinite(ratio):
        raise ValueError("pilot v is undefined with zero between-patient outcome variance")
    return ratio, _training_size(y.size)
