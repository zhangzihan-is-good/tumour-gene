import numpy as np


def patient_quantities(patient_ids, cell_patient, values_a, values_b, *,
                       counts=True, min_cells=30):
    ids = np.asarray(patient_ids, str)
    patients = np.asarray(cell_patient, str)
    if ids.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError("patient_ids must contain unique patient names")
    if patients.ndim != 1 or not np.isin(patients, ids).all():
        raise ValueError("each cell must belong to a listed patient")
    if not isinstance(min_cells, (int, np.integer)) or min_cells < 30:
        raise ValueError("eligibility requires at least 30 cells")
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.shape != patients.shape or b.shape != patients.shape:
        raise ValueError("each gene must have one value per cell")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a < 0).any() or (b < 0).any():
        raise ValueError("gene values must be finite and nonnegative")
    if counts:
        a, b = a >= 1, b >= 1
    elif (a > 1).any() or (b > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    positions = {p: i for i, p in enumerate(ids)}
    codes = np.array([positions[p] for p in patients], dtype=np.intp)
    n = np.bincount(codes, minlength=len(ids))
    eligible = n >= min_cells
    ma, mb, q = (np.full(len(ids), np.nan) for _ in range(3))
    for i in np.flatnonzero(eligible):
        take = codes == i
        ma[i], mb[i] = a[take].mean(), b[take].mean()
        q[i] = np.mean(a[take] * b[take])
    return {"n": n, "mean_a": ma, "mean_b": mb, "q": q,
            "c": q - ma * mb, "eligible": eligible}


def coexpression(values, *, min_patients=6):
    values = np.asarray(values, float)
    if values.ndim != 1:
        raise ValueError("supply one patient vector per target")
    good = np.isfinite(values)
    return float(values[good].mean()) if good.sum() >= min_patients and good.any() else np.nan


def group_difference(q, groups, contrast, *, min_patients=6):
    q, groups = np.asarray(q, float), np.asarray(groups)
    if q.ndim != 1 or groups.shape != q.shape or len(contrast) != 2 or contrast[0] == contrast[1]:
        raise ValueError("supply matching patient arrays and two distinct ordered groups")
    parts = [coexpression(q[groups == g], min_patients=min_patients) for g in contrast]
    return parts[0] - parts[1]
