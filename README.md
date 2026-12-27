# tumour-gene

Study a pair of tumour genes when existing patients have only targeted panel measurements. Plan measurements for a target effect, estimate patient outcomes and use the resulting interval to decide whether to recruit further patients.

## Workflow

```mermaid
flowchart TD
    M{"0. Do all M panel-only patients have both genes on the panel?"}
    M -->|Yes| O["Compute observed q and c and request a measured-only interval"]
    M -->|No| P["1. Plan recruitment using the paper cohorts"]
    P -->|Use a pilot| V["2. Profile 6–24 patients, estimate v and revise the total"]
    P -->|Skip pilot| A["3. Complete profiling and run the prespecified analysis once"]
    V --> A
    O --> E{"Can the interval be estimated?"}
    A --> E
    E -->|No| R["Report the reason returned by prediction_intervals"]
    E -->|Yes| Z{"Does the interval include zero?"}
    Z -->|No| C["Report the direction"]
    Z -->|Yes| D{"Does the study aim to plan further recruitment?"}
    D -->|No| F["Report the interval and the unresolved direction"]
    D -->|Yes| N["4. Estimate further recruitment and the current detectable effect"]
```

0. **Start with the M patients who already have panel measurements.** If both genes are on the panel, compute each eligible patient's joint detection fraction `q` and covariance `c`. Use all eligible patients for the interval, mark them measured, and pass `f=None` to `prediction_intervals`. Go to step 4 to interpret the result.
1. **Plan.** Download the repository and open `calculator/index.html` locally, or call `additional_patients`. By default, both use the paper cohorts' prediction-error variance ratios ($v$).
2. **Pilot (optional).** Fully profile 6–24 eligible patients, with at least three per group for a contrast. Estimate `pilot_v` with held-out predictions from the source you will use for planning. These patients count toward the revised total. The paper tested only a 12-patient pilot, and smaller pilots estimate $v$ less precisely. Supplementary Note 4 considered rule-sampled co-expression pairs with one gene on the panel and predictions from the panel model. For these pairs, the planned count was within a factor of 1.5 of the count required by the pair's own $v$ for **84%** with a pilot and **96%** without one. The pilot did little to improve planning in those cohorts. Its main use is for studies that differ substantially from the paper cohorts.
3. **Profile and analyse once.** Fully measure the remaining patients up to the planned total. Run `draw_predictions`, optionally combine it with `xverse_predictions` using `average_predictions`, and use `prediction_intervals` for the conclusion. Run the prespecified analysis once.
4. **Interpret the interval.** If the interval is unavailable, report its `reason`. If it excludes zero, report the direction. If it includes zero, report the inconclusive interval or, if the study aims to extend recruitment, call `next_step` for the additional count and the minimum effect detectable with the current patients. Repeated looks as patients accrue increase the error rate. Fix the additional count before recruitment, then analyse once more after all additional patients are measured.

## Installation and examples

Install with `python -m pip install .`. To include PyTorch for xVERSE, run `pip install ".[xverse]"`. Run the [quickstart](examples/quickstart.py) with `python examples/quickstart.py` for the workflow on synthetic counts, or run `python examples/calculator_only.py` for a short planning example. Both run offline by default. To include xVERSE in the quickstart, run `python examples/quickstart.py --xverse`. To run the standalone calculator offline, download the repository and open [calculator/index.html](calculator/index.html) in a local browser.

## Plan

Call `additional_patients(300, 40, "c", "one_missing")` to plan for a typical pair. Specify `effect` and between-patient `sd` to plan for your target. Choose `"c"` for co-expression or `"delta"` for a difference in joint detection between groups. For a difference, supply the two group SDs in contrast order and the first group's planned fraction (`group_share`). The case is `"both_present"`, `"one_missing"` or `"both_missing"`. Set `level` to 0.95 or 0.99 and `power` to 0.80, 0.90, 0.95 or 0.99.

`N_req` is the fully measured reference requirement. `paper_rule_n` (also `n_M`) and `groups` give the paper-rule recruitment count and its allocation, subject to the design minima. `n_range` spans the reference targets or curves. `mde_at_paper_count` and `power_at_paper_count` check that allocation. When an effect and SDs are available, `power_checked_n` and `power_checked_groups` give the first feasible integer allocation reaching the selected power. Use these to plan recruitment to that power. A direct `n_req` alone provides a paper-rule count. `max_patients` counts new patients including the pilot. `cap_groups`, `mde_at_cap` and `power_at_cap` describe the exact cap allocation. `not_reachable_within_cap` means the design is expected to fall short of the selected power throughout that budget.

For a difference, supply `existing_groups=(M1, M2)` in contrast order when the counts are known. With only a total, the calculator uses the planned share for existing patients, rounding group 1 to the nearest integer with ties up. Missing-gene designs need three additional and six eligible patients per group. A pilot's measured patients count toward both minima. For co-expression, a two-patient plan requires the measured-only interval. Cross-fitting a missing gene needs at least three measured patients.

## Pilot

Profile the panel and the pair in $n_p=6$–$24$ eligible patients. Use `patient_quantities` for observations and `draw_predictions` for held-out panel predictions. For a panel-only plan, use those predictions as `f`. For a joint plan, run frozen `xverse_predictions` with the panel available at deployment and average its predictions with the held-out panel predictions using `average_predictions`. Check the returned source for your target and use that same source when replanning. A `panel_unavailable` result needs to be resolved before estimating $v$. Pass the aligned patient vectors for one target to `v, t = pilot_v(y, f)`. For a difference, pass the group labels, ordered contrast and intended study `group_share`. Below 12 patients, leave-one-patient-out fitting gives $t=n_p-1$. At 12 or more, four folds give a nominal training size $t=3n_p/4$, which can be fractional.

Replan with `additional_patients(..., pilot_v=v, pilot_n=n_p)`. The default `pilot_n` is 12. For a contrast the calculator assumes an even split, assigning an odd patient to group 1. Supply the actual `pilot_groups=(n1, n2)` for a different split, with at least three in each group. Subtract the patients already measured in each group from the selected allocation.

## Profile and predict

Fully measure the remaining additional patients. In each cell type, `patient_quantities` uses raw counts of at least one for detection and requires 30 cells per patient. Use `coexpression` for the equal-weight mean of patient covariances or `group_difference` for the difference between group means of joint detection. Call `draw_predictions` again with all measured patients as trainers and all enrolled patients as the prediction pool. Existing patients' off-panel counts may be `NaN`.

For frozen, zero-shot xVERSE predictions, supply the same cell and patient axes and a name from the [tissue table](src/tumour_gene/_vendor/xverse/tissue_name_to_id_map.csv). Both predictors match cell types by exact string, including spaces and underscores. In ordinary use, the matrix needs only the `panel_genes` columns. They supply both the decoder inputs and the observed detections for measured endpoints. The adapter uses the rerun's HGNC lookup and accepts Ensembl IDs with or without version suffixes. It matches each target endpoint to an exact measured column name first, then to a unique column with the same Ensembl ID. Use an exact name to resolve ambiguous matches. The two endpoints must identify distinct genes. Panel genes that map to the same decoder position are omitted from the model input. Unmeasured model inputs are masked at −1.

For the paper's panel-size experiment, pass the tested panel as `panel_genes` and the original immuno-oncology panel's measured endpoint columns as `measured_genes`. Include both sets of columns in `counts`. The optional `measured_genes` list defaults to `panel_genes` and specifies which endpoints use observed detection. Only `panel_genes` determine the decoder input and which cells have zero total panel counts.

```python
f_c_x, f_q_x = xverse_predictions(counts, genes, cell_patient, cell_type, panel_genes,
                                  targets, patient_ids, tissue="lung")
f_q, sources = average_predictions(f_q_panel, f_q_x, eligible, groups=groups, contrast=contrast)
```

Use the same procedure with the two `c` arrays for co-expression. The source is `panel+xverse` when both predictors cover every eligible patient in the analysis, or `panel` when only the panel predictions are complete. Use the returned source for planning. If no patients qualify or panel predictions are incomplete, the function returns the panel row with source `panel_unavailable` and warns which target rows need attention. Check eligibility, cell type labels and missing predictions before planning. xVERSE excludes cells with zero total panel counts. A missing off-panel prediction in any remaining cell of that type makes the corresponding patient's target unavailable. Apply the study's 30-cell eligibility mask when combining predictions and constructing intervals.

Pass `weights_path` for a local copy of the published checkpoint. Otherwise the first inference downloads 743,120,441 bytes to the per-user cache under `tumour_gene/xverse`. Both paths verify the published SHA-256. The default device is CUDA when available and CPU otherwise. Use `device="cpu"` or adjust `batch_size` (default 8) as needed.

### From cell records to an interval

Here `cells` has one row per cell, with columns `patient_id`, `cell_type` and one nonnegative integer count column per gene. In this example gene `A` and all genes except `B` are on the panel. Existing patients can have missing counts for `B`. The patient table `patients` is indexed by unique patient ID and has columns `group` (clinical group A or B) and `fully_measured` (Boolean). The example estimates the tumour-cell group difference in joint detection of genes `A` and `B`.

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
target = ("tumour", "A", "B")
targets = [target]
target_row = targets.index(target)
prediction_patient_ids = ids
f_c, f_q = draw_predictions(cells.loc[:, genes], genes, cells["patient_id"], cells["cell_type"],
                            panel_genes, targets, prediction_patient_ids, ids[measured])
f = pd.Series(f_q[target_row], index=prediction_patient_ids).reindex(ids)
interval = prediction_intervals(y, f, eligible, measured, groups=patients["group"],
                                contrast=("A", "B"))
```

Here `prediction_patient_ids` is the patient order passed to `draw_predictions`. For co-expression, use `pair["c"]` and the corresponding row of `f_c`, and omit both `groups` and `contrast`. With both genes present, mark all patients measured and pass `None` for predictions.

## Interval and conclusion

Pass measured outcomes `y`, predictions `f`, eligibility and measured masks to `prediction_intervals`. Use patient covariances for co-expression, or joint detection fractions with `groups` and an ordered `contrast` for a difference. Leave unmeasured outcomes as `NaN`. Read `estimate`, `lower`, `upper` and `conclusion` for each target. A positive or negative interval excludes zero. A target with incomplete predictions over its eligible study patients uses measured outcomes alone. For a contrast, each group needs six eligible patients. Each estimated mean needs at least two eligible measured patients. The `reason` field explains an unavailable interval.

## Add more patients?

Call `next_step(intervals.iloc[i], effect=target_effect, power=.8, max_patients=cap)` for one target. An interval excluding zero returns its direction. The `current_mde` uses the returned interval’s SE and degrees of freedom at the actual allocation. For an interval containing zero, specify a meaningful target effect. Omitting it uses the absolute observed estimate for exploratory planning. `prospective_method`, `v_used` and `prospective_mde_at_current_n` describe the planning estimator. Switching estimators after seeing an interval changes the conditions for inference. `paper_rule_n` gives the unlimited-population variance-equivalent count. `power_checked_n` (also `n_total`), `n_more` and `group_more` use the prospective power check, the existing allocation and the planned share. The cap includes everyone already fully measured. A powered design can still yield an interval containing zero. In a finite cohort, `group_remaining` counts unenrolled patients in each group, `N − M − n`. The check uses finite-population variances and can return `not_reachable_within_cohort`. The wrong-direction bound of $\alpha/2$ applies across repetitions of a single prespecified equal-tailed analysis. Repeated looks at accumulating data require a sequential design for the same guarantee.

## Public functions

Patient and target order follows the input. A target matrix has one row per target and one column per patient. All outcome and prediction matrices and eligibility, measurement and group vectors must share the same patient axis and order. Target-specific inputs must also share the target axis and order. Align labeled pandas inputs explicitly before calling. Unlabeled arrays are positional.

| Function | Inputs and result |
| --- | --- |
| `additional_patients` | Panel size, existing count, quantity, case and optional design inputs → recruitment plan. |
| `patient_quantities` | Patient IDs, cell-to-patient IDs and two count vectors for one cell type → cell counts, eligibility, marginal fractions, joint fraction `q` and covariance `c` per patient. |
| `coexpression` | Patient covariances → mean over eligible patients. |
| `group_difference` | Patient joint fractions, group labels and ordered contrast → first mean minus second mean. |
| `draw_predictions` | Cell-by-gene counts, genes, cell patient IDs, cell types, panel genes, `(cell type, gene A, gene B)` triples, output IDs and training IDs → predicted `(c, q)` matrices. |
| `xverse_predictions` | Panel counts, the same axes and targets, output IDs and tissue name → frozen target-by-patient `(c, q)` matrices. |
| `average_predictions` | Aligned panel and external patient predictions → a prediction array and one source per target. Both predictors must cover all eligible patients in the analysis for that row to use the equal-weight average. |
| `pilot_v` | Measured and held-out predicted values of one target in 6–24 patients → variance ratio and nominal training size `(v, t)`. |
| `prediction_intervals` | Outcome and prediction vectors or matrices, Boolean eligible and measured masks → one row per target with bounds, SE, degrees of freedom, finite-cohort flag, group_N, group_M, group_n, prediction use, conclusion and `v_study`. |
| `next_step` | One interval row, optional effect, power and cap → decision, direction, recruitment counts, current MDE and explanatory messages. |

## How it works

For patient $i$, $q_i$ is the fraction of cells detecting both genes and $c_i=q_i-p_{A,i}p_{B,i}$, where the two margins are that patient's detection fractions. The targets are $c=\bar c$ over eligible patients and $\Delta=\bar q_1-\bar q_2$ over the two groups. Each outer fold fits one transformation to all cell types of the training patients using $\log(1+\mathrm{CP10K})$ with panel-only library sizes, training-cell standardization and up to 20 principal components. Ridge logistic regression predicts each missing gene with equal total cell weight per patient. Within each cell type, patient-grouped inner cross-validation selects the penalty on the transformed scores. Fitted probabilities are clipped to $[10^{-8},1-10^{-8}]$. Outer folds follow the supplied trainer order. The paper supplied a pre-randomized patient order. An on-panel partner contributes its observed detection as a feature and as its own detection indicator. Predicted $q_i$ averages the cellwise products of the two detection probabilities. Predicted $c_i$ subtracts the product of the patient margins. Each measured patient is held out once below 12 trainers, including draws of three or six. At 12 or more, four folds give the held-out predictions. All trainers contribute to the final fit for existing patients.

With $M$ eligible existing patients, $n$ eligible fully measured patients, predictions $f_i$ for all $K=M+n$, and measured residuals $r_i=Y_i-f_i$, the estimate and its default patient-population variance are

$$
\hat\theta=\frac{1}{K}\sum_{i=1}^{K}f_i+\frac{1}{n}\sum_{i\text{ measured}}r_i,
\qquad
\widehat V=\frac{s_Y^2}{K}+\left(\frac1n-\frac1K\right)s_r^2 .
$$

Both sample variances use the measured patients and denominator $n-1$. For the paper's within-cohort evaluation, set `population_size=N` to the eligible cohort size. This replaces $1/K$ in the **outcome variance coefficient** with $1/K-1/N$. For a contrast supply `population_size=(N1, N2)`, the eligible sizes of the two groups. With measured outcomes alone, the variance is $s_Y^2/n$, or $(1/n-1/N)s_Y^2$ in a finite cohort. The interval is $\hat\theta\pm t_{1-\alpha/2,\nu}\sqrt{\widehat V}$ with $\nu=n-1$. For a difference, subtract the group estimates and add their variances. Its degrees of freedom are $(V_1+V_2)^2/[V_1^2/(n_1-1)+V_2^2/(n_2-1)]$.

The default uses each pair’s own outcome and residual variances. For multiple pairs profiled in the same patients, set `pooled=True` and pass one `pool_labels` entry and one unordered `gene_pairs` entry per target. Use a common label only within a cohort, panel, cell type, case and prediction source. For each arm, let $a=1/K-1/N$ and $b=1/n-1/K$, with $1/N=0$ for the population estimand. Empirical Bayes shrinks $(a s_Y^2+b s_r^2)/(a+b)$ using other complete-prediction targets measured in the same patients, excluding every occurrence of the target’s unordered gene pair. The arm variance is the posterior variance times $a+b$. The t or Welch calculation uses the posterior arm degrees of freedom. Targets with incomplete predictions use their own measured-only variance and degrees of freedom. A fully measured finite cohort has zero sampling variance. `v_study` always uses the target's own sample variances.

The calculator finds the smallest fully measured $N_{\rm req}$ satisfying $|\theta|\ge(t_{1-\alpha/2,\nu}+z_{\rm power})\,\mathrm{SE}(N_{\rm req})$. For $c$, $\mathrm{SE}(N)=s_Y/\sqrt N$. For $\Delta$, it allocates $N$ proportionally, rounds the first group to the nearest integer (ties up), and uses $\mathrm{SE}^2=s_1^2/N_1+s_2^2/N_2$ with Welch degrees of freedom. For a missing gene, the required additional count satisfies

$$
\frac{v}{n}+\frac{1-v}{M+n}\le\frac{1}{N_{\rm req}} .
$$

For $c$, $v=s_r^2/s_Y^2$. For $\Delta$, form the numerator and denominator separately as $s_1^2/p+s_2^2/(1-p)$ using the corresponding residual or outcome variances and group 1 share $p$. For a pilot, use the intended study share, including when the pilot has a different group allocation. For the final interval's `v_study`, `group_share` defaults to the eligible group fraction. The initial calculator uses reference curves for panel and training size. A pilot multiplies each reference curve by $v_{\rm pilot}/v_{\rm ref}(t)$ at its nominal training size $t=t(n_p)$. After profiling, `next_step` holds the measured $v$ fixed, clipped to $[0,1]$. At $v\ge1$, planning uses measured patients alone. For the power check, each group contributes $s_g^2[v/n_g+(1-v)/(M_g+n_g)]$ with its own measured degrees of freedom. The paper and current-interval MDE use the paper’s rounded $z_{0.8}=0.84$. The prospective power check uses the normal quantile at the selected power. When both genes are already on the panel, the single-group paper requirement before the interval minimum is $\max(0,N_{\rm req}-M)$.

## Data and models used in the paper

This repository contains no raw patient-level or cell-level data and no model weights. Its three [reference tables](src/tumour_gene/data) hold training-size curves (`base_curves.csv`), panel-size multipliers (`panel_ratios.csv`) and target-level summaries (`typical_targets.csv`) giving target ID, cohort, panel, cell type, case, quantity, absolute effect and between-patient SDs (by group for a contrast).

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

This package is licensed under the GNU General Public License, version 3 or later (`GPL-3.0-or-later`). [Full license](LICENSE).

The bundled xVERSE model code is copyright © 2024 Xiaohui Jiang and Jichun Xie. Its source header grants GPL version 3 or later. Commercial users seeking alternative license terms may contact the upstream authors. The [xVERSE NOTICE](src/tumour_gene/_vendor/xverse/NOTICE) gives their exact wording, contact details, upstream revision and the changes made here.

The xVERSE weights are downloaded separately from Hugging Face, where the model license is listed as `gpl-3.0`. [Xie-Lab/xVERSE weights](https://huggingface.co/Xie-Lab/xVERSE/tree/068921c1d14e3171f1ddce14003c59fe64f9684e).
