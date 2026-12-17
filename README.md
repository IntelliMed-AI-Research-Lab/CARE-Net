# CARE-Net

**Reconstructing missing cardiovascular measurements from the observed fields in a record**

[Open the notebook](CARE-Net.ipynb) · [Run a smoke test](#run-a-smoke-test) · [Reproduce the experiments](#reproduce-the-experiments) · [Inspect the saved audit](saved-run-audit.json)

CARE-Net estimates missing numerical values and categorical probabilities in mixed-type cardiovascular records. For example, when maximum heart rate is hidden, the model uses the measurements still available in that record and a prior learned from training data. The experiments measure how accurately the model recovers hidden values and how well its uncertainty estimates describe the errors.

This repository accompanies the manuscript **CARE-Net: A Mask-Conditioned Adaptive Prior-to-Context Reconstruction Framework with Entropic Risk Optimization and Decoupled Conformal Uncertainty for Heterogeneous Cardiovascular Measurements** by Md Irfanul Kabir Hira, Anichur Rahman, and Md Shohel Rana.

> **Research scope**  
> The experiments evaluate reconstruction under simulated missingness. They do not predict disease or mortality, establish clinical safety, or validate the replacement of measured patient values.

## What's included

| File | Purpose |
| --- | --- |
| [CARE-Net.ipynb](CARE-Net.ipynb) | Complete 25-code-cell workflow for data preparation, training, comparisons, analysis, and export |
| [requirements.txt](requirements.txt) | Direct Python dependencies for local use, without version pins |
| [saved-run-audit.json](saved-run-audit.json) | Audit extracted from the executed research notebook, with local archive paths and sizes omitted |
| [.gitignore](.gitignore) | Exclusions for local data, generated results, checkpoints, and notebook caches |

The notebook has cleared outputs. The repository contains no raw records, trained weights, or full results archives. The saved audit records the outcome of the original run. It cannot regenerate the experiments on its own.

## Run a smoke test

The first code cell defaults to a **full research run**. For a quick installation check, change these three assignments in that cell before running anything else.

```python
os.environ["CARE_PROFILE"] = "smoke"
os.environ["CARE_FIXTURE"] = "1"
os.environ["CARE_SKIP_PLOTS"] = "1"
```

Run code cells 1–12 in order. The fixture generates artificial records locally, uses seed 71 and limits neural training to three epochs. Check the printed run summary and `CARE_Net_Final_smoke/status.json`. Look for matching planned and completed counts and zero errors. The manuscript analysis expects the full research grid, so stop after cell 12 for this test. Exclude fixture results from scientific reporting.

### Local environment

From the repository root, create an isolated environment and open the notebook.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab CARE-Net.ipynb
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The notebook selects CUDA when available and otherwise uses the CPU. The saved run used CUDA, and its notebook metadata reports Python 3.13.16. For a GPU run, check that the installed PyTorch build detects your accelerator with `torch.cuda.is_available()`.

## Reproduce the experiments

### Kaggle

1. Import `CARE-Net.ipynb` into a private Kaggle notebook. Select a GPU and enable Internet access, or attach all five input files listed below.
2. Use a fresh kernel and restore the research settings in the first code cell.
3. Select **Save Version → Save & Run All**. Cell 12 starts the experiments. Cells 13–25 verify, summarize, and package results.
4. Check the final audit before downloading the archives. Save the full archive if you plan to rerun analyses later.

```python
os.environ["CARE_PROFILE"] = "research"
os.environ["CARE_FIXTURE"] = "0"
os.environ["CARE_SKIP_PLOTS"] = "0"
os.environ["CARE_HOURS"] = "10"
```

### Configuration and restart behavior

| Variable | Meaning |
| --- | --- |
| `CARE_PROFILE` | Use `research` for the full protocol or `smoke` for a reduced test. |
| `CARE_FIXTURE` | Set to `1` only with `smoke`. The research profile rejects artificial fixtures. |
| `CARE_SKIP_PLOTS` | Set to `0` for the publication workflow. Skipping base figures leaves the figure audit incomplete. |
| `CARE_HOURS` | Cooperative time budget in hours. The default of 10 is a budget, not a runtime estimate. |
| `CARE_DATA` | Directory searched recursively for exact input filenames. Defaults to `/kaggle/input`. |
| `CARE_OUT` | Root for this run. Defaults to `CARE_Net_Final_<profile>` under `/kaggle/working` when available, otherwise under the current directory. |

For local inputs, add `os.environ["CARE_DATA"] = "./data"` to the first cell. To keep experiments separate, give each a distinct parent directory, for example `os.environ["CARE_OUT"] = "./outputs/run01/CARE_Net_Final_research"`. Some exports are written beside the run directory.

If the run stops early, retain the whole output directory, restart the kernel, and run again with the same inputs and settings. The notebook recognizes completed evaluations by `DONE.json`. A fingerprint mismatch requires a fresh output directory. The notebook stores a fixed source hash in cell 1, so use a new output location after editing model code even if the fingerprint check passes.

## Data sources

The loader checks the run's `raw/` cache first, then `CARE_DATA`, then the URLs below. These are the endpoints configured in the notebook. For offline use, save each file under the exact name shown, including the D4 filename.

| Dataset | Required files | Raw rows | Prepared rows | Numeric / categorical |
| --- | --- | ---: | ---: | ---: |
| D1 · Combined clinical records | [heart_statlog_cleveland_hungary_final.csv](https://raw.githubusercontent.com/erdenahmet11/Heart-Disease-Prediction/master/heart_statlog_cleveland_hungary_final.csv) | 1,190 | 918 | 5 / 6 |
| D2 · Synthetic Internet of Medical Things (IoMT) | [synthetic_IoMT_40.csv](https://raw.githubusercontent.com/joy-dutta/eHealth-dataset/main/synthetic_IoMT_40.csv) and [synthetic_IoMT_70.csv](https://raw.githubusercontent.com/joy-dutta/eHealth-dataset/main/synthetic_IoMT_70.csv) | 240,000 | 12,000 | 5 / 0 |
| D3 · Cleveland clinical records | [processed.cleveland.data](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data) | 303 | 303 | 5 / 8 |
| D4 · Heart failure clinical records | [heart_failure_clinical_records_dataset.csv](https://archive.ics.uci.edu/static/public/519/data.csv) | 299 | 299 | 6 / 5 |

Counts describe the saved run. The pipeline removes exact predictor duplicates and records with fewer than two available predictors. D2 contributes 6,000 sampled records per profile using sampling seed 42. For D1 and D3, nonpositive resting blood pressure and cholesterol values are treated as missing. Outcome labels are excluded from reconstruction.

Compare `source_manifest.json` and `tables/data_audit.csv` across runs. The manifest records source URLs and SHA-256 hashes. File contents at external URLs can change. Follow the original providers' terms and attribution requirements. Keep row-level outputs and checkpoints out of public commits unless their release has been reviewed.

## How CARE-Net works

1. **Mask eligible values.** Hide a subset of available fields while retaining at least one observation per eligible record. Naturally missing values never serve as ground truth.
2. **Encode each field.** Numerical projections and categorical embeddings represent values. Feature identity and missingness distinguish an absent value from a measured zero.
3. **Reconstruct from context.** Mask-conditioned queries attend to observed keys. An adaptive gate combines the contextual estimate with a training-derived prior. For a numerical feature, the prediction is $\hat{x}_j=\pi_j+g_j(a_j-\pi_j)$, where $\pi_j$ is the prior, $a_j$ the contextual prediction, and $g_j$ the gate.
4. **Learn error scale separately.** The point objective combines mean loss and entropic risk across masking groups. A detached scale head estimates numerical residual scale without sending its loss gradient through the shared representation.
5. **Select and calibrate.** Validation selects checkpoints. A separate calibration split supplies feature-wise conformal thresholds for numerical intervals and categorical prediction sets.

**CARE-Net-Blend** combines two separately fitted models, CARE-Net and CARE-v2Mean. Validation selects the CARE-Net weight from 0, 0.25, 0.50, 0.75, and 1. The blend combines numerical predictions and categorical probabilities before calibration. Its scale is a moment-based approximation.

## Evaluation protocol

| Design choice | Research configuration |
| --- | --- |
| Within-source tasks | D1, D2, D3, D4 |
| Transfer tasks | D1 → D3, D3 → D1, D2 profile 40 → 70 and 70 → 40 |
| Split seeds | 71, 233, 557, 1021, 4051 |
| Training masks | MCAR, MAR, MNAR at 10%, 30%, and 50% |
| Test masks | MCAR, MAR, MNAR, BLOCK, MNAR_LOW at 10%, 30%, 50%, and 70% |
| Model | 48-dimensional tokens, one Transformer encoder layer, four attention heads |
| Training | AdamW, learning rate 0.001, batch size up to 256, at most 100 epochs, patience 14 |
| Objective | Entropic risk weight 0.35, temperature 0.15, scale loss weight 0.25 |
| Nominal conformal coverage | 90% and 95% |

MCAR masks uniformly. MAR uses a retained anchor to bias selection. MNAR favors large absolute values, while MNAR_LOW favors small ones. BLOCK removes consecutive fields with wraparound. These are simulated mechanisms. Per-record constraints can make realized rates differ from nominal rates.

Within each source, roughly 55% of records train the model and 15% each support validation, calibration, and testing. Transfer uses source-only training, validation, and calibration with the target held out for testing. For D1 ↔ D3, the code removes exact D1 matches on age, sex, resting blood pressure, cholesterol, and maximum heart rate. This reduces observable overlap but cannot establish patient independence.

### Comparisons and outcomes

The within-source benchmark includes Median-Mode, KNN, Iterative-BR, Conditional-ET, Conditional-HGB, Mixed-MIWAE, Masked-MLP, Masked-Transformer, the CARE-v1 family, CARE-Net, its controlled variants, and the blend. Transfer uses a smaller comparator set.

| Comparison | Question |
| --- | --- |
| CARE-v2Mean | What changes when the entropic risk weight is zero? |
| CARE-v2NoGate | What changes when the prediction bypasses prior interpolation? |
| CARE-v2Joint | What changes when numerical likelihood and representation learning are coupled? This comparison changes both the loss and gradient paths. |
| CARE-Net-Blend | What does validation-selected mixing add at the cost of a second fit? |

The primary metric is standardized numerical mean absolute error (MAE), averaged across features. Lower values indicate smaller reconstruction errors. Report categorical recovery separately. For conformal results, read coverage alongside finite width and the fraction of unbounded intervals. A high coverage value alone can conceal uninformative intervals.

## Saved research run

The executed notebook reported **560 completed evaluations with zero run errors**. The [saved audit](saved-run-audit.json) records a final `PASS`. These are historical checks from the supplied run. A new execution produces its own audit.

| Check | Recorded outcome |
| --- | ---: |
| Within-source evaluations | 4 datasets × 17 configurations × 5 seeds = 340 |
| Transfer evaluations | 4 directions × 11 configurations × 5 seeds = 220 |
| Evaluation breakdown | 520 base fits + 40 blend evaluations |
| Matched scenario rows | 560 × 20 = 11,200 |
| PNG/PDF figure pairs | 193 original + 39 additional = 232 |
| Additional tables | 61 CSV, 57 LaTeX, 57 HTML |

The export counts cover the full analysis collection. The manuscript groups selected plots into 13 figures and presents 18 tables. The notebook does not reproduce every final typesetting or figure-layout edit.

## Finding the results

Code cell numbers count executable cells only.

| Cells | What to inspect |
| --- | --- |
| 1–4 | Settings, imports, acquisition, schema construction, splits, and masks |
| 5–9 | CARE-Net, comparators, blending, calibration, and per-run evaluation |
| 10–12 | Analysis definitions, archive utilities, and experiment execution |
| 13–15 | Verification, packaging, and previews |
| 16–20 | Research-grid validation, reporting tools, data audit, benchmarks, and ablations |
| 21–24 | Robustness, calibration, retention, transfer, feature errors, training curves, and occlusion |
| 25 | Methodology export, integrated audit, and combined archive |

Under the research output root, start with `status.json`, `manifest.json`, `FINAL_OUTPUT_VERIFICATION.json`, and `INTEGRATED_FINAL_AUDIT.json`. The manifest records the device and key software versions. Check `tables/metrics.csv` for scenario-level results and `splits/` for the partition records.

| Archive | Location | Use |
| --- | --- | --- |
| `CARE_Net_FINAL_RESULTS.zip` | Run root | Detailed run artifacts for reanalysis |
| `CARE_Net_PAPER_RESULTS.zip` | Run root | Original tables, figures, and gallery |
| `CARE_Net_Manuscript_Analysis.zip` | Parent of run root | Additional analyses, methodology, and HTML index |
| `CARE_Net_ALL_MANUSCRIPT_RESULTS.zip` | Parent of run root | Combined manuscript materials. Extract and open `START_HERE.txt`. |

### Reanalyze without fitting models

In a fresh kernel, run code cells 1–2 with the research profile. Point `CARE_OUT` to a complete existing run before executing cell 2, or place a trusted `CARE_Net_FINAL_RESULTS.zip` under the output parent or Kaggle input directory. Run cells 16–24 to rebuild additional analyses. Cell 16 checks the saved grid. Keep only the intended archive in the search path. For the complete integrated export in cell 25, retain the original results directory and both original ZIPs.

If verification fails, inspect `status.json`, `tables/run_errors.csv`, and the audit's `issues` list. Check for missing inputs, an interrupted run, skipped plots, or a different experimental grid before interpreting results.

## Interpretation and citation

Repeated splits can share records. Split variability is descriptive. Conformal coverage relies on exchangeability and may change under source shift. Occlusion measures sensitivity to removing an input and cannot establish a causal relationship.

When citing this implementation, include the manuscript title and authors above, the repository URL, and the exact release tag or commit used. Cite the original datasets separately. For reproducibility questions, include the run ID, profile, software versions, and a redacted error trace. Omit individual records and private credentials.
