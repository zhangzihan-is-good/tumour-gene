import numpy as np
from scipy.special import expit

from tumour_gene import draw_predictions, patient_quantities, pilot_plan, prediction_intervals


def main():
    rng = np.random.default_rng(37)
    patients = np.array([f"P{i:02d}" for i in range(16)])
    groups = np.where(np.arange(len(patients)) % 2 == 0, "A", "B")
    cell_patient = np.repeat(patients, 40)
    cell_type = np.full(len(cell_patient), "tumour")
    genes = ["PANEL1", "PANEL2", "PANEL3", "PANEL4", "A", "B", "C", "D", "E"]
    anchors = genes[:4]
    signal = np.repeat(rng.normal(0, .8, len(patients)) + .5 * (groups == "A"), 40)
    signal += rng.normal(size=len(cell_patient))
    p = expit(signal[:, None] * np.linspace(.5, 1.5, len(genes)) + rng.normal(0, .3, len(genes)))
    counts = rng.binomial(1, p).astype(float)
    measured_ids = patients[:6]
    measured = np.isin(patients, measured_ids)
    seen = np.isin(cell_patient, measured_ids)
    counts[~seen, len(anchors):] = np.nan
    pairs = [("PANEL1", g) for g in genes[4:]] + [("A", g) for g in genes[5:]]
    targets = [("tumour", a, b) for a, b in pairs]
    pools = ["one" if a in anchors else "neither" for a, b in pairs]
    direct = patient_quantities(patients, cell_patient, counts[:, 0], counts[:, 1])
    eligible = direct["eligible"]
    print("Both on panel, first patient: q =", direct["q"][0], "c =", direct["c"][0])
    y_c = np.full((len(pairs), len(patients)), np.nan)
    y_q = np.full_like(y_c, np.nan)
    for i, (a, b) in enumerate(pairs):
        outcome = patient_quantities(measured_ids, cell_patient[seen],
                                     counts[seen, genes.index(a)], counts[seen, genes.index(b)])
        y_c[i, measured], y_q[i, measured] = outcome["c"], outcome["q"]
    f_c, f_q = draw_predictions(counts, genes, cell_patient, cell_type, anchors, targets,
                                patients, measured_ids)
    f_c[0], f_q[0] = np.nan, np.nan
    settings = dict(pool_labels=pools, gene_pairs=pairs)
    for name, y, f, contrast, effect in (("c", y_c, f_c, None, .04),
                                         ("Delta", y_q, f_q, ("A", "B"), .12)):
        intervals = prediction_intervals(y, f, eligible, measured, groups=groups,
                                         contrast=contrast, **settings)
        plan = pilot_plan(y[:, measured], f[:, measured], eligible[measured], effect, 100,
                          groups=groups[measured], contrast=contrast, **settings)
        result = intervals.join(plan)
        result.index = [" / ".join(pair) for pair in pairs]
        print(f"\n{name}, six measured patients; planning for 100 panel-only patients")
        print(result.round(5).to_string())


if __name__ == "__main__":
    main()
