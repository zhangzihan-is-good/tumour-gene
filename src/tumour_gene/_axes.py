import numpy as np
import pandas as pd


def identifiers(values, name):
    raw = np.asarray(values, dtype=object)
    if pd.isna(raw).any():
        raise ValueError(f"{name} contains a missing identifier")
    return raw.astype(str)


def same_axis(axes, name):
    labels = None
    for axis in axes:
        if axis is None:
            continue
        if not isinstance(axis, pd.Index):
            axis = pd.Index(axis)
        missing = (any((codes < 0).any() for codes in axis.codes)
                   if isinstance(axis, pd.MultiIndex) else axis.hasnans)
        if axis.has_duplicates or missing:
            raise ValueError(f"{name} labels must be unique and complete")
        if labels is not None and not labels.equals(axis):
            raise ValueError(f"{name} labels or order differ; explicitly reorder the inputs")
        labels = axis
    return labels


def index_of(value):
    return value.index if isinstance(value, (pd.Series, pd.DataFrame)) else None


def patient_axes(*values, target_values=()):
    patients, targets = [], []
    for value in values:
        if isinstance(value, pd.DataFrame):
            patients.append(value.columns)
            targets.append(value.index)
        elif isinstance(value, pd.Series):
            patients.append(value.index)
    same_axis(patients, "Patient")
    return same_axis(targets + [index_of(x) for x in target_values], "Target")
