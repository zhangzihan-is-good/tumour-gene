# tumour-gene

Estimate tumour gene co-detection in a specific cell type from a targeted panel and plan how many additional patients to profile for both genes.

| Genes on the panel | What each cell contributes |
| --- | --- |
| Both | Use both observed detection indicators. The patient quantities can be calculated directly. |
| One | Use the panel gene's observed detection and predict the other gene. Include the observed indicator as a feature of the model. |
| Neither | Predict detection separately for both genes and average the products of the two probabilities within each patient. |

For the last two cases, profiling both genes in a subset of patients lets their measured prediction errors correct the panel estimates. The package returns 95% intervals for co-expression and for a clinical group difference. A pilot study can also estimate the number of additional patients needed for a specified effect.

## Install and run

From the repository, with Python 3.9 or later, run

```sh
python -m pip install .
python examples/quickstart.py
```

The example generates cell counts for 16 patients. It keeps the off-panel counts for six patients, trains the panel model by leaving each of those patients out in turn, and fits all six to predict the remaining ten. It prints intervals for both target quantities, including one target with missing predictions. It then uses the same six patients as a pilot to plan a study with 100 existing panel-only patients.

## Public functions

Import these functions from `tumour_gene`. In the table, C is the number of cells, P the number of patients, G the number of genes and T the number of targets. Outputs follow the input patient and target order. A target matrix has shape (T, P).

| Function | Inputs | Output |
| --- | --- | --- |
| `patient_quantities` | Patient IDs (P,), cell patient IDs and two raw count vectors (C,) for one cell type. Set `counts=False` for detection probabilities. | Dictionary of (P,) arrays for cell count `n`, `eligible`, detection means `mean_a`, `mean_b`, joint fraction `q` and covariance `c`. |
| `coexpression` | Patient covariances (P,) for one target. | Scalar equal-weight mean of the finite patient quantities. |
| `group_difference` | Joint fractions (P,), group labels (P,) and an ordered pair of group labels. | Scalar difference of the two equal-weight group means, first minus second. |
| `draw_predictions` | Dense or SciPy sparse counts (C, G), gene names (G,), patient and type per cell (C,), panel gene names, ordered (cell type, gene A, gene B) triples, output patient IDs and ordered training IDs. | Two (T, P) arrays in the order predicted c, predicted q. |
| `calibrate_native` | Model name, one gene's scores, raw target counts, patient IDs and cell types on earlier fully profiled cells (C,), plus query scores and types (Q,). | Calibrated detection probabilities (Q,). Call once per gene. |
| `prediction_intervals` | Outcome and prediction matrices (T, P), Boolean eligible and measured masks (P,) or (T, P), pool labels and gene pairs of length T. Optional groups (P,) and contrast. | DataFrame with T rows and columns `estimate`, `lower`, `upper`, `df`, `used_prediction` and `excludes_zero`. |
| `requirement` | Outcomes (T, P), eligible mask, optional groups and contrast. An optional scalar or (T,) `effect` specifies the design effect in place of the observed mean or difference. | Measured-alone requirement (T,). |
| `unexplained` | Outcomes and predictions (T, P), eligible mask, optional groups and contrast. | Raw residual-to-outcome variance ratio (T,). |
| `additional` | Measured-alone requirement, ratio `v`, number `M` of panel-only patients and optional `both_on_panel` flag. Ratios can also be a dictionary indexed by training size. | Integer-valued counts with the broadcast shape of the inputs. NaN and infinity can represent undefined and unbounded requirements. |
| `pilot_plan` | Pilot-only outcomes and predictions (T, P), eligible mask, desired effect (scalar or T values), M, pool labels and gene pairs. Optional groups, contrast and `both_on_panel`. | DataFrame with T rows and columns `N_req`, `v` and `n_additional`. |

## Measurements and predictions

A raw count of at least one is a detection. A patient needs at least 30 cells of the target type. For patient i, qᵢ is the fraction of cells detecting both genes, and cᵢ = qᵢ − pₐᵢ pᵦᵢ, where the two p values are that patient's detection fractions. Patients receive equal weight. The manuscript evaluates a population mean or each contrast arm with at least six eligible patients.

The panel model computes log(1 + CP10K) using only panel counts, standardizes using the training cells, and fits up to 20 principal components. A separate ridge logistic regression predicts each missing gene within a cell type. Cells have equal total weight per patient. Patient-grouped cross-validation selects the penalty. With `cross_fit=True`, up to six additional patients are held out one at a time. Larger draws use four folds in the supplied patient order. With `cross_fit=False`, give disjoint earlier training IDs and pool IDs. In both modes the input matrix contains both sets of cells. Off-panel entries outside the training patients can be NaN. Apply the eligibility mask to patient-level predictions when computing intervals or planning.

For virtual cells, `calibrate_native` takes continuous STATE scores (`state`) or native event probabilities (`scprint2`, `stack`, `uce`). It scales the scores within patient-grouped training folds. A cell-type fit requires three training patients and at least 20 detected and 20 undetected cells, with each class represented in at least two patients. Otherwise it uses the supported gene-wide fit across cell types, or returns NaN when unavailable.

## Intervals

For co-expression, pass cᵢ as `y` and its prediction as `f`. For Δ, pass qᵢ and its prediction with `groups` and an ordered `contrast`. Patients outside the two contrast groups do not contribute. Supply measured patients' outcomes and use NaN for unmeasured outcomes. The measured mask must be a subset of eligibility.

For M eligible patients of whom n are measured, the estimate is the average eligible-patient prediction plus the average measured residual. The squared standard error includes the finite-population and small-sample corrections, giving (1 − n/M)sᵣ²/(n − 1). For Δ the two arm estimates are subtracted, their variances are added, and Welch–Satterthwaite degrees of freedom determine the t interval.

Supply a hashable pool label per target, for example a tuple of cohort, panel, cell type and number of genes on the panel. Pooling further separates targets by their exact measured-patient set. For each arm, other targets in the pool supply a log-moment estimate of a scaled inverse-χ² prior. All records of the target's unordered gene pair are left out together. Fewer than three usable reference variances give zero prior degrees of freedom. Use `pooled=False` for an unpooled interval.

An entirely missing prediction row uses the measured-alone calculation. Its variance prior uses measured outcomes from all other eligible pairs in its pool and draw, including pairs with predictions. A predicted target borrows from residuals for its prediction source. A partial prediction row stays on the prediction path. An arm needs six eligible patients, at least two measured and at least two remaining, finite inputs in the relevant cells and positive raw residual variance. An unavailable interval has NaN numeric fields and a false exclusion flag.

## Planning

`requirement` searches for the smallest integer N satisfying

```text
|θ| ≥ (t₀.₉₇₅,ν + Φ⁻¹(0.80)) × SE(N).
```

For c, N starts at 2, SE² = s²/N and ν = N − 1. For Δ, N starts at 4. Allocate by the observed eligible group proportions, rounding the first arm to the nearest integer with ties up and at least two patients in each arm. Use SE² = s₁²/n₁ + s₂²/n₂ and Welch degrees of freedom. A zero effect with defined variances gives an infinite requirement.

In `additional`, M counts the existing panel-only patients **before** additional profiling. For 0 < v < 1 the function returns the smallest integer n satisfying v/n + (1 − v)/(M + n) ≤ 1/N_req. At M = 0, with missing predictions, or with v ≥ 1, the requirement is N_req. With both genes on the panel, it is max(0, N_req − M). A training-size dictionary is evaluated in the order 12, 6, 3. A smaller available fit replaces the current fit only when the current number required falls below its training size.

Use only pilot columns for `pilot_plan`, with patient-held-out predictions if the pilot trained the model. As in the manuscript's planning code, the specified effect and **raw pilot outcome variances** enter N_req. The ratio v uses **pooled pilot residual and outcome variances**. For Δ, the numerator and denominator each combine the arm variances with inverse arm-size weights. Missing or unhelpful ratios use the measured-alone requirement.

## Data and models used in the paper

This repository contains and redistributes no data or model weights.

Cohorts:

- Pancreatic cancer, Xenium Prime 5K: [GSE343070](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE343070)
- Colorectal cancer, CosMx: [Zenodo 21844902](https://zenodo.org/records/21844902)
- Oesophageal squamous cell carcinoma, single-cell RNA sequencing: [GSE314906](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314906)
- Ovarian cancer, single-cell RNA sequencing: [GSE180661](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180661)
- *EGFR*-mutant lung adenocarcinoma, single-nucleus RNA sequencing: [GSE292469](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE292469)
- Lung adenocarcinoma, single-cell RNA sequencing: [GSE131907](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131907)
- Medulloblastoma, single-cell RNA sequencing: [GSE155446](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE155446)
- Neuroblastoma, single-nucleus RNA sequencing: Human Tumor Atlas Network atlas on CELLxGENE ([Yu et al., 2025](https://doi.org/10.1038/s41588-025-02158-6))
- Melanoma, Xenium 5K: [GSE316387](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE316387)
- Multiple myeloma, Xenium 5K: [Zenodo 23407085](https://zenodo.org/records/23407085)

Models and tools:

- [scPRINT-2](https://doi.org/10.64898/2025.12.11.693702)
- [STATE (SE-600M)](https://doi.org/10.1016/j.cell.2026.07.052)
- [Stack (Stack-Large)](https://doi.org/10.64898/2026.01.09.698608)
- [UCE (33 layers)](https://doi.org/10.1038/s41586-026-10689-z)
- [xVERSE](https://doi.org/10.64898/2026.04.12.718016)
- [Tangram](https://doi.org/10.1038/s41592-021-01264-7)
- [SpaGE](https://doi.org/10.1093/nar/gkaa740)
- [gimVI](https://arxiv.org/abs/1905.02269)
- [TISSUE](https://doi.org/10.1038/s41592-024-02184-y)

## License

[MIT](LICENSE)
