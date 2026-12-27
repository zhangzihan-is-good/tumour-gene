import argparse

import numpy as np
from scipy.special import expit

from tumour_gene import (
    additional_patients, average_predictions, draw_predictions, next_step,
    patient_quantities, pilot_v, prediction_intervals, xverse_predictions,
)


def profile(rng, first_id, arm_sizes, genes, fully_measured):
    groups = rng.permutation(np.repeat(["A", "B"], arm_sizes))
    ids = np.array([f"P{i:03d}" for i in range(first_id, first_id + len(groups))])
    sizes = rng.integers(30, 46, size=len(ids))
    cell_patient = np.repeat(ids, sizes)
    signal = rng.normal(size=len(cell_patient)) + np.repeat(rng.normal(size=len(ids)), sizes)
    loadings = np.linspace(1.2, -.8, len(genes) - 1)
    panel_counts = rng.poisson(np.exp(-.6 + .55 * signal[:, None] * loadings))
    b = np.full(len(signal), np.nan)
    if fully_measured:
        probability = expit(-.7 + .8 * signal + np.repeat(rng.normal(0, .6, len(ids)), sizes))
        b = rng.binomial(1, probability)
    return ids, groups, cell_patient, np.column_stack((panel_counts, b))


def combine(*batches):
    return tuple(np.concatenate(parts, axis=0) for parts in zip(*batches))


def predict(batch, genes, measured_ids, use_xverse, contrast):
    ids, groups, cell_patient, counts = batch
    cell_types = np.full(len(cell_patient), "tumour")
    args = (counts, genes, cell_patient, cell_types, genes[:-1], [("tumour", genes[0], genes[-1])], ids)
    _, f_q = draw_predictions(*args, measured_ids)
    if use_xverse:
        _, external_q = xverse_predictions(*args, tissue="lung")
        f_q, sources = average_predictions(f_q, external_q, groups=groups, contrast=contrast)
        return f_q[0], sources[0]
    return f_q[0], "panel"


def observations(batch):
    ids, _, cell_patient, counts = batch
    return patient_quantities(ids, cell_patient, counts[:, 0], counts[:, -1])["q"]


def main(use_xverse=False):
    rng = np.random.default_rng(37)
    genes = ("ACTG1 ALDOA B2M BAX BGN C1QA C1QB C1QC CALM1 CD14 CD19 CD24 CD34 CD37 "
             "CD44 CD68 CD74 CD79A CD81 CDH1 CLDN4 COL1A1 COL1A2 COL3A1 CXCL12 EGFR "
             "EPCAM FN1 HLA-A HMGB1 ITGA6 KRT7 KRT8 KRT18 KRT19 LUM MKI67 MMP2 MSLN "
             "PECAM1 S100A4 S100A6 S100A8 S100A9 STAT1 TAGLN TOP2A TP53 TUBB VIM VWF").split()
    design = dict(panel_size=50, existing_patients=24, quantity="delta", case="one_missing",
                  effect=.09, sd=[.10, .12], group_share=.5)
    contrast = ("A", "B")
    prior = additional_patients(**design, source="panel+xverse" if use_xverse else "panel")
    print(f"Plan: {prior['power_checked_n']} fully measured patients, across both groups.")

    existing = profile(rng, 0, [12, 12], genes, fully_measured=False)
    pilot = profile(rng, 24, [6, 6], genes, fully_measured=True)
    pilot_q, source = predict(pilot, genes, pilot[0], use_xverse, contrast)
    ratio, training_size = pilot_v(observations(pilot), pilot_q, groups=pilot[1],
                                   contrast=contrast, group_share=design["group_share"])
    plan = additional_patients(**design, pilot_v=ratio, pilot_n=len(pilot[0]), source=source)
    print(f"Pilot v = {ratio:.3f} at t = {training_size:g}. Revised total: "
          f"{plan['power_checked_n']}, including {len(pilot[0])} pilot patients.")

    remaining = np.asarray(plan["power_checked_groups"]) - 6
    extra = profile(rng, 36, remaining, genes, fully_measured=True)
    measured = combine(pilot, extra)
    study = combine(existing, measured)
    ids, groups, _, _ = study
    seen = np.isin(ids, measured[0])
    y = np.full(len(ids), np.nan)
    y[seen] = observations(measured)
    f, _ = predict(study, genes, measured[0], use_xverse, contrast)
    eligible = np.ones(len(ids), dtype=bool)
    intervals = prediction_intervals(y, f, eligible, seen, groups=groups, contrast=contrast,
                                     group_share=design["group_share"])
    print(intervals[["estimate", "lower", "upper", "df", "conclusion", "v_study"]].round(4).to_string(index=False))

    decision = next_step(intervals.iloc[0], effect=design["effect"], max_patients=plan["power_checked_n"] + 12)
    print(f"Next step: {decision['status']}. Direction: {decision['direction']}. "
          f"Further patients: {decision['n_more']}.")
    if decision["current_mde"] is not None:
        print(f"Minimum detectable group difference at n={decision['n']}: {decision['current_mde']:.4f}")
    for message in decision["messages"]:
        print(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xverse", action="store_true", help="Include frozen xVERSE lung predictions.")
    main(parser.parse_args().xverse)
