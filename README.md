<div align="center">

# Panel to Pair

**How many more patients does a tumour gene-pair study need?**

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-2F6EB5)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-2F6EB5?logo=python&logoColor=white)](pyproject.toml)
[![Calculator works offline](https://img.shields.io/badge/calculator-works%20offline-2A9D8F)](calculator/index.html)
[![Virtual cell: xVERSE](https://img.shields.io/badge/virtual%20cell-xVERSE-7B5EA7)](src/tumour_gene/xverse.py)

<img src="docs/banner.svg" width="100%" alt="Patients profiled with a panel, a few profiled for the gene pair, the missing gene predicted for the rest, and the interval narrowing until it excludes zero">

[Workflow](#workflow) · [Installation](#installation) · [Plan](#1-plan) · [Pilot](#2-pilot-optional) · [Analyse](#3-profile-predict-and-analyse) · [Add patients](#4-add-more-patients) · [Method](#method)

</div>

In many tumour studies, most patients were profiled with a targeted panel that lacks one or both genes of the pair of interest. Panel to Pair tells you how many patients to profile for the pair, predicts the missing genes for the panel-only patients, gives the interval for co-expression or a group difference, and says whether more patients are needed. The Python package is `tumour_gene`.

## Workflow

<p align="center"><img src="docs/workflow.svg" width="100%" alt="Workflow: 1 plan, 2 optional pilot, 3 analyse once, 4 read the interval; if it includes zero, next_step gives the patients to add and the analysis is repeated once"></p>

0. **Both genes on the panel.** Compute each patient's `q` and `c` with `patient_quantities`, mark all patients measured, call `prediction_intervals` with `f=None` and go to step 4.
1. **Plan.** Open `calculator/index.html` in a browser, or call `additional_patients`, for the number of patients to profile for the pair.
2. **Pilot (optional).** Profile 6–24 patients for the pair (at least three per group for a group difference), estimate `pilot_v` and replan. Pilot patients count toward the total. A pilot is most useful when your study differs from the cohorts behind the calculator.
3. **Profile and analyse once.** Profile the remaining patients, predict the missing genes for all patients and compute the interval when all planned patients are measured.
4. **Read the interval.** If it excludes zero, report the direction. If it includes zero, report it as inconclusive, or call `next_step` for the number of patients still to add, profile them and analyse once more.

## Installation

```bash
python -m pip install .
python -m pip install ".[xverse]"     # optional: PyTorch for xVERSE
python examples/quickstart.py          # whole workflow on synthetic counts; add --xverse for xVERSE
python examples/calculator_only.py     # planning only
```

Everything runs offline except the first xVERSE call, which downloads the weights. [calculator/index.html](calculator/index.html) also works offline.

## 1. Plan

```python
from tumour_gene import additional_patients
plan = additional_patients(300, 40, "c", "one_missing")   # panel genes, existing patients, quantity, case
```

- **Quantity:** `"c"` (co-expression) or `"delta"` (difference in joint detection between two groups).
- **Case:** `"both_present"`, `"one_missing"` or `"both_missing"`.
- **Target:** without `effect` and `sd` the plan is for a typical pair of the paper's cohorts. For a group difference give the two group SDs in contrast order, the first group's planned share `group_share`, and `existing_groups=(M1, M2)` if known.
- **Options:** `source` (`"panel"` or `"panel+xverse"`), `cell_type`, `level` (0.95 or 0.99), `power` (0.80, 0.90, 0.95 or 0.99), and `max_patients`, the cap on new patients including the pilot.

| Output | Meaning |
| --- | --- |
| `N_req` | Patients needed if every patient were profiled for the pair |
| `paper_rule_n` (`n_M`), `groups` | Additional patients to profile and their split between groups |
| `n_range` | Range over typical targets or over the quartiles of the reference curves |
| `power_checked_n`, `power_checked_groups` | Smallest allocation that reaches the chosen power for your effect and SDs |
| `mde_at_cap`, `power_at_cap` | Detectable effect and power within `max_patients`; `not_reachable_within_cap` marks a shortfall |

Predicting a missing gene needs at least three measured patients. A group difference with a missing gene needs at least three additional and six eligible patients per group; pilot patients count toward both.

## 2. Pilot (optional)

Profile the panel and the pair in 6–24 eligible patients. Get their outcomes with `patient_quantities` and held-out panel predictions with `draw_predictions`. To plan with panel+xVERSE, average those with `xverse_predictions` using `average_predictions` and plan with the source it returns. Then:

```python
v, t = pilot_v(y, f)            # group difference: add groups=, contrast= and group_share=
plan = additional_patients(300, 40, "c", "one_missing", pilot_v=v, pilot_n=n_pilot)
```

For a group difference the pilot is taken as split evenly; pass `pilot_groups=(n1, n2)` otherwise, with at least three in each group. Subtract the pilot patients already profiled in each group from the returned allocation.

## 3. Profile, predict and analyse

Profile the remaining patients for the pair, then, in one cell type:

- `patient_quantities` gives each patient's joint detection fraction `q` and covariance `c`. A gene is detected in a cell with at least one count; a patient needs 30 cells of the type.
- `draw_predictions` predicts `c` and `q` for every patient from the panel, trained on the profiled patients. Existing patients' off-panel counts can be `NaN`.
- `xverse_predictions` (optional) gives frozen, zero-shot xVERSE predictions from the same panel, and `average_predictions` averages them with the panel predictions.
- `prediction_intervals` gives the estimate, interval and conclusion.

The example below estimates the tumour-cell difference in joint detection of genes `A` and `B` between groups `A` and `B`. `cells` has one row per cell with `patient_id`, `cell_type` and one count column per gene, and `B` is not on the panel. `patients` is indexed by patient ID with columns `group` and `fully_measured`.

```python
import pandas as pd
from tumour_gene import draw_predictions, patient_quantities, prediction_intervals

ids = patients.index
tumour = cells.loc[cells["cell_type"].eq("tumour")]
eligible = tumour.groupby("patient_id").size().reindex(ids, fill_value=0).ge(30)
measured = patients["fully_measured"]
measured_ids = ids[eligible & measured]
observed = tumour.loc[tumour["patient_id"].isin(measured_ids)]
pair = patient_quantities(measured_ids, observed["patient_id"], observed["A"], observed["B"])
y = pd.Series(pair["q"], index=measured_ids).reindex(ids)
genes = cells.columns.drop(["patient_id", "cell_type"])
panel_genes = genes.drop("B")
targets = [("tumour", "A", "B")]
f_c, f_q = draw_predictions(cells.loc[:, genes], genes, cells["patient_id"], cells["cell_type"],
                            panel_genes, targets, ids, ids[measured])
f = pd.Series(f_q[0], index=ids)
interval = prediction_intervals(y, f, eligible, measured, groups=patients["group"],
                                contrast=("A", "B"))
```

For co-expression use `pair["c"]` and the matching row of `f_c`, without `groups` and `contrast`. Pass the training patients in random order: the held-out folds follow it.

**Adding xVERSE.**

```python
f_c_x, f_q_x = xverse_predictions(counts, genes, cell_patient, cell_type, panel_genes,
                                  targets, patient_ids, tissue="lung")
f_q, sources = average_predictions(f_q_panel, f_q_x, eligible, groups=groups, contrast=contrast)
```

- **Inputs:** take `tissue` from the [tissue table](src/tumour_gene/_vendor/xverse/tissue_name_to_id_map.csv). `counts` needs only the panel genes; columns can be HGNC symbols or Ensembl IDs, with or without version. Cell types are matched to the targets by exact name.
- **Weights:** pass `weights_path` for a local copy of the weights; otherwise the first call downloads them (743 MB, SHA-256 checked) to the user cache. It runs on CUDA when available; set `device` and `batch_size` to change this.
- **Source:** the returned source is `panel+xverse` when both predictors cover every eligible patient and `panel` otherwise. It is `panel_unavailable` when the panel predictions are incomplete: check eligibility, cell-type labels and missing predictions before planning.
- **Changing panel size:** to test a different panel, pass it as `panel_genes` and the genes measured on the original panel as `measured_genes`.

**Intervals.** Leave unmeasured outcomes as `NaN` and read `estimate`, `lower`, `upper` and `conclusion`; `reason` explains an unavailable interval. A target with incomplete predictions uses its measured patients alone. A group difference needs six eligible patients per group, and each mean needs two measured patients. For a finite cohort pass `population_size=N`, or `(N1, N2)` for a group difference. For many pairs profiled in the same patients, `pooled=True` with one `pool_labels` and one `gene_pairs` entry per target shares the variance across pairs; use one label per cohort, panel, cell type, case and prediction source.

## 4. Add more patients?

```python
step = next_step(intervals.iloc[i], effect=target_effect, power=0.8, max_patients=cap)
```

If the interval excludes zero, `next_step` returns its direction. Otherwise it returns the patients still to add (`n_more`, `group_more`, total `n_total`) and `current_mde`, the smallest effect detectable with the patients you have. Give the smallest effect that matters as `effect`; without it the observed estimate is used. `max_patients` counts everyone fully profiled, including those already measured. In a finite cohort `group_remaining` gives the patients left in each group, and `not_reachable_within_cohort` marks a shortfall. Fix this number before recruiting and analyse once more when all are measured.

## Functions

All patient vectors and matrices share one patient order; matrices have one row per target. Pandas inputs are not realigned and unlabelled arrays are taken by position.

| Function | Inputs → result |
| --- | --- |
| `additional_patients` | Panel size, existing patients, quantity, case, optional design inputs → plan |
| `patient_quantities` | Patient IDs, cell patient IDs, two count vectors of one cell type → per-patient `q`, `c`, margins and eligibility |
| `coexpression` | Patient covariances → mean over eligible patients |
| `group_difference` | Joint fractions, groups, ordered contrast → difference of group means |
| `draw_predictions` | Cell counts, genes, cell patients and types, panel genes, `(cell type, gene A, gene B)` targets, output and training IDs → predicted `(c, q)` |
| `xverse_predictions` | Panel counts, the same axes and targets, output IDs, tissue → xVERSE `(c, q)` |
| `average_predictions` | Panel and xVERSE predictions → averaged predictions and one source per target |
| `pilot_v` | Measured and held-out predicted values of one target → `(v, t)` |
| `prediction_intervals` | Outcomes, predictions, eligible and measured masks → estimate, interval and conclusion per target |
| `next_step` | One interval row, optional effect, power and cap → direction or patients to add, and current detectable effect |

## Method

For patient $i$, $q_i$ is the fraction of cells in which both genes are detected and $c_i=q_i-p_{A,i}\,p_{B,i}$, where $p_{A,i}$ and $p_{B,i}$ are the patient's detection fractions of the two genes. The targets are the mean of $c_i$ over eligible patients and the difference $\Delta$ of the mean $q_i$ between two groups.

**Panel model.** Cells are transformed by $\log(1+\mathrm{CP10K})$ over the panel genes, standardised and reduced to at most 20 principal components. Ridge logistic regression with equal total weight per patient predicts each missing gene, with the penalty chosen by patient-grouped cross-validation within each cell type. An on-panel partner enters with its observed detection. Profiled patients receive held-out predictions (leave one patient out below 12 training patients, four folds from 12), and existing patients receive predictions from all profiled patients.

**Estimate and interval.** With $M$ existing patients, $n$ profiled patients, $K=M+n$, predictions $f_i$ for all patients and residuals $r_i=Y_i-f_i$ for the profiled ones,

```math
\hat\theta=\frac{1}{K}\sum_{i=1}^{K}f_i+\frac{1}{n}\sum_{i\ \mathrm{profiled}}r_i,
\qquad
\widehat V=\frac{s_Y^2}{K}+\left(\frac1n-\frac1K\right)s_r^2 ,
```

with both variances over the profiled patients. The interval is $\hat\theta\pm t_{1-\alpha/2,\,n-1}\sqrt{\widehat V}$. A group difference subtracts the group estimates, adds their variances and uses Welch degrees of freedom. With `population_size=N`, the coefficient $1/K$ of $s_Y^2$ becomes $1/K-1/N$.

**Planning.** `N_req` is the smallest number of fully profiled patients with $|\theta|\ge(t_{1-\alpha/2}+z_{\mathrm{power}})\,\mathrm{SE}$. With a missing gene, the number of additional patients is the smallest $n$ with

```math
\frac{v}{n}+\frac{1-v}{M+n}\le\frac{1}{N_{\mathrm{req}}},
```

where $v=s_r^2/s_Y^2$ is the share of between-patient variance the predictions leave unexplained; for $\Delta$, each variance is combined over the groups as $s_1^2/p+s_2^2/(1-p)$ with first-group share $p$. With both genes on the panel, the number is $\max(0,N_{\mathrm{req}}-M)$. The calculator takes $v$ from reference curves over panel size and the number of training patients. A pilot of $n_p$ patients rescales the curve to its own $v$ at its training size, $n_p-1$ below 12 patients and $3n_p/4$ from 12. `next_step` uses the measured $v$, truncated to $[0,1]$.

## Data and models used in the paper

The repository holds no patient-level data and no model weights. Its [reference tables](src/tumour_gene/data) contain the training-size curves (`base_curves.csv`), panel-size multipliers (`panel_ratios.csv`) and the effects and between-patient SDs of the typical targets (`typical_targets.csv`).

### Cohorts

- Pancreatic cancer, Xenium Prime 5K: [GSE343070](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE343070)
- Colorectal cancer, CosMx: [Zenodo 21844902](https://zenodo.org/records/21844902)
- Oesophageal squamous cell carcinoma, single-cell RNA sequencing: [GSE314906](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314906)
- Ovarian cancer, single-cell RNA sequencing: [GSE180661](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180661)
- *EGFR*-mutant lung adenocarcinoma, single-nucleus RNA sequencing: [GSE292469](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE292469)
- Lung adenocarcinoma, single-cell RNA sequencing: [GSE131907](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131907)
- Medulloblastoma, single-cell RNA sequencing: [GSE155446](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE155446)
- Liver cancer, single-cell RNA sequencing: [GSE151530](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE151530)
- Melanoma, Xenium 5K: [GSE316387](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE316387)
- Multiple myeloma, Xenium 5K: [Zenodo 23407085](https://zenodo.org/records/23407085)

### Models

**Virtual cell models**

- [xVERSE](https://doi.org/10.64898/2026.04.12.718016)
- [scPRINT-1](https://doi.org/10.1038/s41467-025-58699-1)
- [scPRINT-2](https://doi.org/10.64898/2025.12.11.693702)
- [AIDO.Cell](https://doi.org/10.1101/2024.11.28.625303)
- [STATE (SE-600M)](https://doi.org/10.1016/j.cell.2026.07.052)
- [Stack (Stack-Large)](https://doi.org/10.64898/2026.01.09.698608)
- [UCE (33 layers)](https://doi.org/10.1038/s41586-026-10689-z)
- [scFoundation](https://doi.org/10.1038/s41592-024-02305-7)

**Gene network models**

- [scGPT (whole-human)](https://doi.org/10.1038/s41592-024-02201-0)
- [CellFM](https://doi.org/10.1038/s41467-025-59926-5)
- [TranscriptFormer (TF-Sapiens)](https://doi.org/10.1101/2025.04.25.650731)

## License

GNU General Public License, version 3 or later ([LICENSE](LICENSE)).

The bundled xVERSE code is copyright © 2024 Xiaohui Jiang and Jichun Xie, under GPL version 3 or later; for commercial licence terms, contact the authors (see the [xVERSE NOTICE](src/tumour_gene/_vendor/xverse/NOTICE)). The weights are downloaded from [Hugging Face](https://huggingface.co/Xie-Lab/xVERSE/tree/068921c1d14e3171f1ddce14003c59fe64f9684e), where they are listed as `gpl-3.0`.
