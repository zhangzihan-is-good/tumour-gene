import csv
import hashlib
import inspect
import os
from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import numpy as np

from ._axes import identifiers
from .panel_model import _dense, _names, _prediction_inputs


_DATA = Path(__file__).parent / "_vendor" / "xverse"
_URL = "https://huggingface.co/Xie-Lab/xVERSE/resolve/068921c1d14e3171f1ddce14003c59fe64f9684e/xVERSE_384.pth"
_SHA256 = "850e48905cd66e3d9d85858faa0126caed451cc0b8786133a9c2650a4d0fd21c"
_SIZE = 743120441


class _WeightRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))):
            raise ValueError("Unexpected redirect while downloading the xVERSE weights")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _verified(path):
    if path.stat().st_size != _SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == _SHA256


def _weight_file(weights_path):
    if weights_path is not None:
        path = Path(weights_path).expanduser()
        if not _verified(path):
            raise ValueError(f"{path} does not match the published xVERSE_384.pth size and SHA-256")
        return path
    cache = os.environ.get("XDG_CACHE_HOME") or os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    path = Path(cache) / "tumour_gene" / "xverse" / "xVERSE_384.pth"
    if path.is_file() and _verified(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with build_opener(_WeightRedirect()).open(_URL, timeout=120) as src, partial.open("wb") as dst:
            for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
                dst.write(chunk)
        if not _verified(partial):
            raise ValueError("Downloaded xVERSE weights failed size or SHA-256 verification")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


@lru_cache(maxsize=1)
def _reference():
    with (_DATA / "ensg_keys_high_quality.txt").open(encoding="utf-8") as source:
        vocab = {name.strip().split(".")[0]: i for i, name in enumerate(source)}
    with (_DATA / "hgnc_to_ensembl.csv").open(encoding="utf-8", newline="") as source:
        symbols = {row["symbol"]: row["ensembl_id"] for row in csv.DictReader(source)}
    with (_DATA / "tissue_name_to_id_map.csv").open(encoding="utf-8", newline="") as source:
        tissues = {row["tissue_name"]: int(row["tissue_id"]) for row in csv.DictReader(source)}
    return vocab, symbols, tissues


def _load_model(torch, weights_path, device):
    from ._vendor.xverse.utils_model import XVerseModel

    options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    checkpoint = torch.load(_weight_file(weights_path), map_location="cpu", **options)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = XVerseModel(num_samples=None, hidden_dim=384)
    missing = model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()},
                                    strict=False).missing_keys
    if any(not k.startswith("cell_type_head.") for k in missing):
        raise ValueError(f"xVERSE checkpoint is missing model parameters: {missing}")
    return model.requires_grad_(False).to(device).eval()


def _decode(torch, model, panel, input_slots, output_slots, tissue, device):
    full = torch.full((len(panel), model.total_gene), -1., device=device)
    full[:, input_slots] = torch.as_tensor(panel, dtype=torch.float32, device=device)
    tissue_ids = torch.full((len(panel),), tissue, dtype=torch.long, device=device)
    with torch.inference_mode(), (torch.autocast("cuda") if device.type == "cuda" else nullcontext()):
        mu = model(full, tissue_ids)[0][:, output_slots]
    probabilities = -np.expm1(-mu.float().cpu().numpy())
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("xVERSE produced an invalid detection probability")
    return probabilities


def xverse_predictions(counts, genes, cell_patient, cell_type, panel_genes, targets,
                       patient_ids, tissue, *, measured_genes=None, weights_path=None, device=None, batch_size=8):
    """Return frozen xVERSE predictions of (c, q) in target-by-patient order."""
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise ImportError('xverse_predictions requires PyTorch. Install with pip install ".[xverse]".') from exc
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    counts, columns, patients, types, anchors, pool = _prediction_inputs(
        counts, genes, cell_patient, cell_type, panel_genes, patient_ids)
    vocab, symbols, tissues = _reference()
    if tissue not in tissues:
        raise ValueError(f"Unknown xVERSE tissue {tissue!r}. Choose from: {', '.join(sorted(tissues))}")
    device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    def identity(gene):
        name = gene if gene.startswith("ENSG") else symbols.get(gene, gene)
        return name.split(".", 1)[0] if name.startswith("ENSG") else name

    measured = anchors if measured_genes is None else _names(measured_genes, "measured_genes", allow_empty=True)
    by_identity = defaultdict(list)
    measured_columns = {}
    for name in measured:
        if name not in columns:
            raise ValueError(f"measured gene {name!r} is absent from the count matrix")
        measured_columns[name] = columns[name]
        by_identity[identity(name)].append(name)

    def measured_column(gene):
        if gene in measured_columns:
            return measured_columns[gene]
        matches = by_identity.get(identity(gene), [])
        if len(matches) > 1:
            raise ValueError(f"Ambiguous measured gene {gene!r}: {matches}. Use an exact column name.")
        return measured_columns[matches[0]] if matches else None

    panel = counts[:, [columns[g] for g in anchors]]
    slots = [vocab.get(identity(g)) for g in anchors]
    multiplicity = Counter(slots)
    inputs = [i for i, s in enumerate(slots) if s is not None and multiplicity[s] == 1]
    input_slots = [slots[i] for i in inputs]
    targets = list(targets)
    by_type = {}
    for i, target in enumerate(targets):
        ct, a, b = identifiers(target, "target cell type and genes")
        if identity(a) == identity(b):
            raise ValueError("each target needs two distinct genes")
        by_type.setdefault(ct, []).append((i, a, b))
    positions = {p: i for i, p in enumerate(pool)}
    patient_codes = np.array([positions.get(p, -1) for p in patients], dtype=np.intp)
    c = np.full((len(targets), len(pool)), np.nan)
    q = np.full_like(c, np.nan)
    model = None
    for ct, pairs in by_type.items():
        names = list(dict.fromkeys(g for _, a, b in pairs for g in (a, b)))
        endpoints = {g: measured_column(g) for g in names}
        observed = [g for g in names if endpoints[g] is not None]
        observed_columns = [endpoints[g] for g in observed]
        inferred = [g for g in names if endpoints[g] is None and identity(g) in vocab]
        output_slots = [vocab[identity(g)] for g in inferred]
        margins = {g: np.zeros(len(pool)) for g in names}
        joints = {i: np.zeros(len(pool)) for i, _, _ in pairs}
        sizes = np.zeros(len(pool), dtype=np.int64)
        rows = np.flatnonzero((types == ct) & (patient_codes >= 0))
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            x = _dense(panel[batch])
            valid = x.sum(axis=1) > 0
            if not valid.any():
                continue
            x, people = x[valid], patient_codes[batch[valid]]
            np.add.at(sizes, people, 1)
            values = {g: np.full(len(x), np.nan) for g in names}
            if observed:
                detections = _dense(counts[np.ix_(batch[valid], observed_columns)]) >= 1
                values.update(zip(observed, detections.T))
            mapped = x[:, inputs]
            active = mapped.sum(axis=1) > 0
            if inferred and active.any():
                if model is None:
                    model = _load_model(torch, weights_path, device)
                decoded = _decode(torch, model, mapped[active], input_slots, output_slots, tissues[tissue], device)
                for j, g in enumerate(inferred):
                    values[g][active] = decoded[:, j]
            for g in names:
                np.add.at(margins[g], people, values[g])
            for i, a, b in pairs:
                np.add.at(joints[i], people, values[a] * values[b])
        keep = sizes > 0
        for i, a, b in pairs:
            q[i, keep] = joints[i][keep] / sizes[keep]
            c[i, keep] = q[i, keep] - (margins[a][keep] / sizes[keep]) * (margins[b][keep] / sizes[keep])
    return c, q
