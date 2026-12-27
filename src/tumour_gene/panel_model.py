import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


from ._axes import identifiers, index_of, patient_axes, same_axis
from .intervals import _arms, _mask, _matrix, _predictions
from .quantities import _counts


def _weights(patients):
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    return w * len(w) / w.sum()


def _dense(x):
    values = np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("observed counts must be finite")
    return values


def _normalize(counts):
    x = np.ascontiguousarray(_dense(counts))
    return np.log1p(10000 * x / np.maximum(1, x.sum(axis=1))[:, None])


def _scores(panel, training, query, seed):
    x = _normalize(panel[training])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.
    x = (x - mean) / scale
    pca = PCA(n_components=min(20, x.shape[1], len(x) - 1), svd_solver="randomized",
              iterated_power=3, random_state=seed).fit(x)
    return pca.transform(x), pca.transform((_normalize(panel[query]) - mean) / scale)



def _fit(x, y, patients, penalty, seed):
    weights = _weights(patients)
    if np.all(y == y[0]):
        return (np.dot(y, weights) + 1) / (weights.sum() + 2)
    model = LogisticRegression(C=penalty, solver="lbfgs", max_iter=300,
                               tol=1e-5, random_state=seed)
    return model.fit(x, y, sample_weight=weights)


def _predict(model, x):
    if np.isscalar(model):
        return np.full(len(x), model)
    return model.predict_proba(x)[:, 1]


def _with_partner(x, partner):
    return x if partner is None else np.column_stack((x, partner))


def _ridge_predictions(y, patients, scores, inner_folds, partner, partner_query, seed):
    x, query = (_with_partner(z, extra) for z, extra in zip(scores, (partner, partner_query)))
    penalties = (.1, 1., 10.)
    penalty = 1.
    if np.any(y != y[0]):
        losses = np.empty((len(penalties), len(y)))
        for train, valid in inner_folds:
            train_x, valid_x = x[train], x[valid]
            for i, candidate in enumerate(penalties):
                model = _fit(train_x, y[train], patients[train], candidate, seed)
                prob = np.clip(_predict(model, valid_x), 1e-8, 1 - 1e-8)
                losses[i, valid] = -np.where(y[valid], np.log(prob), np.log1p(-prob))
        scores_cv = np.average(losses, axis=1, weights=_weights(patients))
        penalty = penalties[np.flatnonzero(scores_cv <= scores_cv.min() + 1e-12)[0]]
    model = _fit(x, y, patients, penalty, seed)
    return np.clip(_predict(model, query), 1e-8, 1 - 1e-8)


def _names(values, name, *, allow_empty=False):
    ids = identifiers(values, name)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name} must be an ordered sequence of unique names")
    if not allow_empty and not len(ids):
        raise ValueError(f"{name} must contain at least one name")
    return ids


def _events(counts, rows, col):
    return _dense(counts[rows, col]).ravel() >= 1


def _predict_type(counts, columns, anchors, patients, targets, train, query, scores, model_seed):
    ids = patients[train]
    n_patients = len(np.unique(ids))
    observed = {}
    fitted = {}
    inner_folds = []
    if n_patients >= 2 and scores is not None:
        splitter = GroupKFold(n_splits=min(5, n_patients))
        inner_folds = list(splitter.split(train, groups=ids))
    else:
        scores = None

    def margin(gene, partner):
        if gene in anchors:
            if gene not in observed:
                observed[gene] = _events(counts, query, columns[gene])
            return observed[gene]
        key = (gene, partner if partner in anchors else None)
        if key not in fitted:
            if scores is None:
                fitted[key] = np.full(len(query), np.nan)
            else:
                partner_tr = partner_q = None
                if partner in anchors:
                    partner_tr = _events(counts, train, columns[partner])
                    partner_q = margin(partner, gene)
                labels = _events(counts, train, columns[gene])
                fitted[key] = _ridge_predictions(labels, ids, scores, inner_folds,
                                                 partner_tr, partner_q, model_seed)
        return fitted[key]

    for index, a, b in targets:
        yield index, margin(a, b), margin(b, a)


def _prediction_inputs(counts, genes, cell_patient, cell_type, panel_genes, patient_ids):
    cell_axes = [index_of(v) for v in (counts, cell_patient, cell_type)]
    same_axis(cell_axes, "Cell")
    if isinstance(counts, pd.DataFrame):
        same_axis([counts.columns, genes], "Gene")
    genes = _names(genes, "genes")
    anchors = _names(panel_genes, "panel_genes")
    pool = _names(patient_ids, "patient_ids")
    patients = identifiers(cell_patient, "cell_patient")
    types = identifiers(cell_type, "cell_type")
    if sparse.issparse(counts):
        entries = counts if counts.format in ("csr", "csc", "coo") else counts.tocoo()
        _counts(entries.data, allow_missing=True)
        counts = sparse.csr_matrix(counts)
    else:
        counts = _counts(counts, allow_missing=True)
    if patients.ndim != 1 or types.shape != patients.shape or counts.shape != (len(patients), len(genes)):
        raise ValueError("counts, cells and genes must have matching axes")
    columns = {g: i for i, g in enumerate(genes)}
    if any(g not in columns for g in anchors):
        raise ValueError("a panel gene is absent from the count matrix")
    return counts, columns, patients, types, anchors, pool


def draw_predictions(counts, genes, cell_patient, cell_type, panel_genes, targets,
                     patient_ids, training_patients, *, cross_fit=True,
                     pca_seed=352011, model_seed=353510):
    """Return target-by-patient predictions of c and q in the requested order."""
    counts, columns, patients, types, anchors, pool = _prediction_inputs(
        counts, genes, cell_patient, cell_type, panel_genes, patient_ids)
    training = _names(training_patients, "training_patients")
    if len(training) < 2 or not np.isin(training, patients).all():
        raise ValueError("supply cells from at least two training patients")
    if cross_fit and not np.isin(training, pool).all():
        raise ValueError("cross-fit training patients must be in the prediction pool")
    if not cross_fit and np.isin(training, pool).any():
        raise ValueError("separate training and query patients when cross_fit=False")
    panel_set = set(anchors)
    panel = counts[:, [columns[g] for g in anchors]]
    targets = list(targets)
    by_type = {}
    for i, (ct, a, b) in enumerate(targets):
        ct, a, b = identifiers((ct, a, b), "target cell type and genes")
        if a == b or a not in columns or b not in columns:
            raise ValueError("each target needs two distinct genes in the count matrix")
        by_type.setdefault(str(ct), []).append((i, a, b))
    c = np.full((len(targets), len(pool)), np.nan)
    q = np.full_like(c, np.nan)
    positions = {p: i for i, p in enumerate(pool)}
    folds = [(training, pool[~np.isin(pool, training)])]
    if cross_fit:
        for held in np.array_split(training, len(training) if len(training) < 12 else 4):
            folds.append((training[~np.isin(training, held)], held))
    needs_model = any(a not in panel_set or b not in panel_set
                      for pairs in by_type.values() for _, a, b in pairs)
    for train_ids, query_ids in folds:
        train_rows = np.flatnonzero(np.isin(patients, train_ids))
        query_rows = np.flatnonzero(np.isin(patients, query_ids))
        if not len(query_rows):
            continue
        scores = None
        if needs_model and len(train_rows) >= 2 and len(train_ids) >= 2:
            scores = _scores(panel, train_rows, query_rows, pca_seed)
        for ct, pairs in by_type.items():
            train_mask = types[train_rows] == ct
            query_mask = types[query_rows] == ct
            ids, sizes = np.unique(patients[query_rows[query_mask]], return_counts=True)
            query_mask &= np.isin(patients[query_rows], ids[sizes >= 30])
            if not query_mask.any():
                continue
            query = query_rows[query_mask]
            view = (scores[0][train_mask], scores[1][query_mask]) if scores is not None else None
            ids, inverse, sizes = np.unique(patients[query], return_inverse=True, return_counts=True)
            cols = [positions[p] for p in ids]
            for i, a, b in _predict_type(counts, columns, panel_set, patients, pairs,
                                         train_rows[train_mask], query, view, model_seed):
                joint = np.bincount(inverse, weights=a*b) / sizes
                q[i, cols] = joint
                c[i, cols] = joint - (np.bincount(inverse, weights=a) / sizes
                                      * np.bincount(inverse, weights=b) / sizes)
    return c, q


def average_predictions(f_panel, f_other, eligible=None, *, groups=None, contrast=None):
    """Return predictions and one source per target based on coverage of eligible study patients."""
    patient_axes(f_panel, f_other, eligible, groups)
    panel = _matrix(f_panel)
    other = _predictions(f_other, panel.shape)
    if np.isinf(panel).any() or (f_other is not None and np.shape(f_panel) != np.shape(f_other)):
        raise ValueError("supply matching prediction arrays and use NaN for missing values")
    included = np.logical_or.reduce(_arms(panel.shape[1], groups, contrast))
    keep = included if eligible is None else included & _mask(eligible, panel.shape)
    panel_ready = np.any(keep, axis=-1) & np.all(~keep | np.isfinite(panel), axis=1)
    complete = panel_ready & np.all(~keep | np.isfinite(other), axis=1)
    sources = np.where(panel_ready, "panel", "panel_unavailable")
    if not panel_ready.all():
        rows = np.flatnonzero(~panel_ready).tolist()
        warnings.warn(f"Panel predictions unavailable for target rows {rows}. Check cell type labels, "
                      "eligibility and panel coverage before selecting a planning source.", stacklevel=2)
    combined = np.where(complete[:, None], (panel + other) / 2, panel)
    result = combined[0] if np.ndim(f_panel) == 1 else combined
    if isinstance(f_panel, pd.DataFrame):
        result = pd.DataFrame(result, index=f_panel.index, columns=f_panel.columns)
    elif isinstance(f_panel, pd.Series):
        result = pd.Series(result, index=f_panel.index, name=f_panel.name)
    return result, np.where(complete, "panel+xverse", sources).tolist()
