import numpy as np


from ._axes import identifiers, index_of, patient_axes, same_axis


def _counts(values, *, allow_missing=False):
    values = np.asarray(values)
    if np.iscomplexobj(values):
        raise ValueError("raw counts must be nonnegative integers")
    if values.dtype.kind not in "biuf":
        values = values.astype(float)
    for block in np.nditer(values, flags=["buffered", "external_loop", "zerosize_ok"]):
        if (block < 0).any():
            raise ValueError("raw counts must be nonnegative integers")
        if block.dtype.kind == "f":
            if np.isinf(block).any() or (block > np.floor(block)).any():
                raise ValueError("raw counts must be nonnegative integers")
            if not allow_missing and np.isnan(block).any():
                raise ValueError("observed counts must be finite")
    return values


def patient_quantities(patient_ids, cell_patient, values_a, values_b, *,
                       counts=True, min_cells=30):
    """Compute detection margins, joint detection and covariance within each patient."""
    same_axis(map(index_of, (cell_patient, values_a, values_b)), "Cell")
    ids = identifiers(patient_ids, "patient_ids")
    patients = identifiers(cell_patient, "cell_patient")
    if ids.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError("patient_ids must contain unique patient names")
    if patients.ndim != 1 or not np.isin(patients, ids).all():
        raise ValueError("each cell must belong to a listed patient")
    if not isinstance(min_cells, (int, np.integer)) or min_cells < 30:
        raise ValueError("eligibility requires at least 30 cells")
    if counts:
        a, b = _counts(values_a) >= 1, _counts(values_b) >= 1
    else:
        a, b = np.asarray(values_a, float), np.asarray(values_b, float)
        if not (np.all((0 <= a) & (a <= 1)) and np.all((0 <= b) & (b <= 1))):
            raise ValueError("probabilities must lie in [0, 1]")
    if a.shape != patients.shape or b.shape != patients.shape:
        raise ValueError("each gene must have one value per cell")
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


def coexpression(values, *, min_patients=1):
    """Average finite patient covariances with one vote per eligible patient."""
    patient_axes(values)
    values = np.asarray(values, float)
    if values.ndim != 1:
        raise ValueError("supply one patient vector per target")
    good = np.isfinite(values)
    return float(values[good].mean()) if good.sum() >= min_patients and good.any() else np.nan


def group_difference(q, groups, contrast, *, min_patients=6):
    """Subtract the second group's mean joint detection fraction from the first's."""
    if min_patients < 6:
        raise ValueError("each contrast group requires at least six eligible patients")
    patient_axes(q, groups)
    q, groups = np.asarray(q, float), np.asarray(groups)
    if q.ndim != 1 or groups.shape != q.shape or len(contrast) != 2 or contrast[0] == contrast[1]:
        raise ValueError("supply matching patient arrays and two distinct ordered groups")
    parts = [coexpression(q[groups == g], min_patients=min_patients) for g in contrast]
    return parts[0] - parts[1]
