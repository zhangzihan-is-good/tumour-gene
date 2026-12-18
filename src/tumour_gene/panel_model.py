import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def _weights(patients):
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    return w * len(w) / w.sum()


def _dense(x):
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float64)


def _counts(values):
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("observed counts must be finite and nonnegative")
    return values


def _normalize(counts):
    x = _counts(_dense(counts))
    return np.log1p(10000 * x / np.maximum(1, x.sum(axis=1))[:, None])


def _scores(panel, training, query, seed):
    x = _normalize(panel[training])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.
    x = (x - mean) / scale
    pca = PCA(n_components=min(20, x.shape[1], len(x) - 1), svd_solver="randomized",
              iterated_power=3, random_state=seed).fit(x)
    return pca.transform(x), pca.transform((_normalize(panel[query]) - mean) / scale)


def _scale(x):
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)


def _fit(x, y, patients, penalty, native, seed):
    weights = _weights(patients)
    if len(np.unique(y)) == 1:
        return (np.average(y, weights=weights) * weights.sum() + 1) / (weights.sum() + 2)
    model = LogisticRegression(C=penalty, solver="lbfgs", random_state=seed,
                               max_iter=500 if native else 300, tol=1e-6 if native else 1e-5)
    return model.fit(x, y, sample_weight=weights)


def _predict(model, x):
    if np.isscalar(model):
        return np.full(len(x), model, dtype=float)
    return model.predict_proba(x)[:, 1]


def _ridge_predictions(x, y, patients, query, *, native=False, seed=None):
    if len(np.unique(patients)) < 2:
        return np.full(len(query), np.nan)
    if len(np.unique(y)) == 1:
        return _predict(_fit(x, y, patients, 1., native, seed), query)
    splits = GroupKFold(n_splits=min(5, len(np.unique(patients)))).split(x, y, patients)
    weights = _weights(patients)
    penalties = (.1, 1., 10.)
    oof = np.empty((len(penalties), len(y)))
    for tr, va in splits:
        train, valid = x[tr], x[va]
        if native:
            mean, scale = _scale(train)
            train, valid = (train - mean) / scale, (valid - mean) / scale
        for row, penalty in enumerate(penalties):
            fitted = _fit(train, y[tr], patients[tr], penalty, native, seed)
            oof[row, va] = _predict(fitted, valid)
    prob = np.clip(oof, 1e-8, 1 - 1e-8)
    losses = np.average(-(y * np.log(prob) + (1 - y) * np.log1p(-prob)), axis=1, weights=weights)
    penalty = penalties[np.flatnonzero(np.abs(losses - losses.min()) <= 1e-12)[0]]
    if native:
        mean, scale = _scale(x)
        x, query = (x - mean) / scale, (query - mean) / scale
    return _predict(_fit(x, y, patients, penalty, native, seed), query)


def _names(values, name):
    ids = np.asarray(values, dtype=str)
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name} must be a nonempty ordered sequence of unique names")
    return ids


def _events(counts, rows, col):
    return _counts(_dense(counts[rows, col]).ravel()) >= 1


def _predict_type(counts, columns, panel_genes, patients, targets, train_rows, query_rows,
                  x, query, model_seed):
    cache = {}
    observed = {}

    def margin(gene, partner):
        if gene in panel_genes:
            if gene not in observed:
                observed[gene] = _events(counts, query_rows, columns[gene])
            return observed[gene]
        key = (gene, partner if partner in panel_genes else None)
        if key not in cache:
            train_features, query_features = x, query
            if key[1] is not None:
                train_partner = _events(counts, train_rows, columns[partner])
                query_partner = margin(partner, gene)
                train_features = np.column_stack((x, train_partner))
                query_features = np.column_stack((query, query_partner))
            labels = _events(counts, train_rows, columns[gene]).astype(float)
            fitted = _ridge_predictions(train_features, labels, patients[train_rows],
                                        query_features, seed=model_seed)
            cache[key] = np.clip(fitted, 1e-8, 1 - 1e-8)
        return cache[key]

    for target, a, b in targets:
        yield target, margin(a, b), margin(b, a)


def draw_predictions(counts, genes, cell_patient, cell_type, panel_genes, targets,
                     patient_ids, training_patients, *, cross_fit=True,
                     pca_seed=352011, model_seed=353510):
    genes = _names(genes, "genes")
    anchors = _names(panel_genes, "panel_genes")
    pool = _names(patient_ids, "patient_ids")
    training = _names(training_patients, "training_patients")
    patients, types = np.asarray(cell_patient, str), np.asarray(cell_type, str)
    counts = sparse.csr_matrix(counts) if sparse.issparse(counts) else np.asarray(counts)
    if patients.ndim != 1 or types.shape != patients.shape or counts.shape != (len(patients), len(genes)):
        raise ValueError("counts, cells and genes must have matching axes")
    if len(training) < 2 or not np.isin(training, patients).all():
        raise ValueError("supply cell rows from at least two training patients")
    if cross_fit and not np.isin(training, pool).all():
        raise ValueError("cross-fit training patients must be in the prediction pool")
    if not cross_fit and np.isin(training, pool).any():
        raise ValueError("earlier training patients and prediction patients must be disjoint")
    columns = {g: i for i, g in enumerate(genes)}
    panel_set = set(anchors)
    if not panel_set.issubset(columns):
        raise ValueError("a panel gene is absent from the count matrix")
    panel = counts[:, [columns[g] for g in anchors]]
    by_type = {}
    targets = list(targets)
    for i, (ct, a, b) in enumerate(targets):
        if a == b or a not in columns or b not in columns:
            raise ValueError("each target needs two distinct genes from the count matrix")
        by_type.setdefault(str(ct), []).append((i, a, b))
    folds = [(training, pool[~np.isin(pool, training)])]
    if cross_fit:
        for held in np.array_split(training, len(training) if len(training) <= 6 else 4):
            folds.append((training[~np.isin(training, held)], held))
    c = np.full((len(targets), len(pool)), np.nan)
    q = np.full_like(c, np.nan)
    patient_index = {p: i for i, p in enumerate(pool)}
    for train, query in folds:
        train_rows = np.flatnonzero(np.isin(patients, train))
        query_rows = np.flatnonzero(np.isin(patients, query))
        if not len(query_rows):
            continue
        if len(train_rows) < 2:
            continue
        x, z = _scores(panel, train_rows, query_rows, pca_seed)
        for ct, pairs in by_type.items():
            tr = types[train_rows] == ct
            qr = types[query_rows] == ct
            rows = query_rows[qr]
            if not len(rows):
                continue
            within = [(patient_index[p], patients[rows] == p) for p in np.unique(patients[rows])]
            predictions = _predict_type(counts, columns, panel_set, patients, pairs,
                                        train_rows[tr], rows, x[tr], z[qr], model_seed)
            for target, a, b in predictions:
                for col, keep in within:
                    pa, pb = a[keep], b[keep]
                    joint = np.mean(pa * pb, dtype=float)
                    q[target, col] = joint
                    c[target, col] = joint - np.mean(pa, dtype=float) * np.mean(pb, dtype=float)
    return c, q


def _native_scores(model, scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or np.isinf(scores).any():
        raise ValueError("supply one finite score or NaN per cell")
    if model == "state":
        return scores
    if model not in ("scprint2", "stack", "uce") or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scprint2, stack and uce require event probabilities in [0, 1]")
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def calibrate_native(model, scores, target_counts, patients, cell_type, query_scores, query_type):
    scores, query = _native_scores(model, scores), _native_scores(model, query_scores)
    patients, types, query_type = (np.asarray(v, str) for v in (patients, cell_type, query_type))
    counts = _counts(np.asarray(target_counts, dtype=float))
    if (any(v.shape != scores.shape for v in (counts, patients, types))
            or query_type.shape != query.shape):
        raise ValueError("training and query vectors must align with their respective cells")
    y = (counts >= 1).astype(float)
    available = np.isfinite(scores)
    result = np.full(len(query), np.nan)
    pooled = np.zeros(len(query), dtype=bool)

    def supported(mask):
        return (len(set(patients[mask])) >= 3
                and all((mask & (y == v)).sum() >= 20 and len(set(patients[mask & (y == v)])) >= 2
                        for v in (0., 1.)))

    def predict(mask, rows):
        result[rows] = _ridge_predictions(scores[mask, None], y[mask], patients[mask],
                                          query[rows, None], native=True)

    for ct in np.unique(query_type):
        rows = (query_type == ct) & np.isfinite(query)
        if rows.any():
            mask = available & (types == ct)
            if supported(mask):
                predict(mask, rows)
            else:
                pooled |= rows
    if pooled.any() and supported(available):
        predict(available, pooled)
    return result
