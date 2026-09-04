# Sparse Uncertainty Quantification for a Cost-Ordered Testing Hierarchy in MCI-to-Alzheimer's Conversion

Code for an MSc dissertation on predicting which patients with mild cognitive impairment go
on to develop Alzheimer's disease, using only baseline data, and on deciding **which tests are
worth buying** for which patients.

Priyanshu Srivastava — MSc Computer Science
School of Electronics and Computer Science, University of Southampton
Supervisor: Dr. Mahesan Niranjan

## What the project does

Three modalities are available at a patient's first visit, and they differ enormously in cost:
a bedside cognitive test (MMSE, free), a structural MRI scan, and a cerebrospinal fluid assay
requiring a lumbar puncture. Five sparse classifiers are fitted on the same 776 patients — one
per modality plus two fusions — so that any difference between them is a difference in inputs
and nothing else.

Each model reports not just a prediction but a **confidence**, and is allowed to decline to
answer. That turns the ranking of modalities into a spending rule: run the free test on
everyone, escalate only the patients the model in hand is unsure about, and add each new test
to what is already known rather than swapping it in. Two escalation strategies are measured
against each other on an identical partition, and a counterfactual audit asks what would have
been missed by never re-testing the patients a cheap model was already confident about.

## Requirements

Python 3.10 or later.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

`scikit-learn` is used only for stratified splitting and cross-validation folds. The
classifier itself is implemented from scratch in [`src/adniuq/clg_lasso.py`](src/adniuq/clg_lasso.py).

## Data

**No ADNI data is in this repository, and none may be.** Access is granted per investigator
under the ADNI Data Use Agreement, which permits analysis but forbids redistribution. Supply
your own copy of the four source tables:

```
<data dir>/
├── *DXSUM*.csv                          diagnostic trajectory
├── Cognitive/All_Subjects_MMSE_*.csv    MMSE
├── MRI/All_Subjects_UCSFFSX7_*.csv      FreeSurfer morphometry
└── CSF/UPENNBIOMK_ROCHE_ELECSYS_*.csv   Elecsys CSF biomarkers
```

Tables are located by filename pattern, not by a hard-coded path, so a later ADNI release can
be substituted without editing any code.

```bash
set ADNIUQ_DATA_DIR=C:\path\to\adni       # default: ./data/raw
set ADNIUQ_OUTPUT_DIR=C:\path\to\outputs  # default: ./outputs
```

## Running

```bash
python run.py list          # the twelve stages, in order
python run.py all           # the full pipeline, start to finish
python run.py s10_modality_handoff --help
```

Each stage is a self-contained CLI step that reads files written by earlier stages and writes
its own, so any stage can be re-run alone. Seeds are fixed and recorded for partitioning,
cross-validation and resampling; a result row that already exists is updated in place rather
than duplicated.

## Pipeline

Stages are numbered in execution order, and each writes to the output directory of the same
number.

| Stage | Writes to | Produces |
|---|---|---|
| `s01_baseline_data` | `01_baseline_data` | per-modality baseline row per patient, with the signed month offset from *t*=0 and a coverage audit |
| `s02_trimodal_baseline` | `02_trimodal_baseline` | the 776-patient tri-modal intersection, taken on values rather than rows |
| `s03_conversion_labels` | `03_conversion_dataset` | converter / stable label and time to first AD diagnosis |
| `s04_mmse_conversion` | `03_conversion_dataset` | MMSE modelling table; fixes the canonical 70/30 split, written as a column and read by every later stage |
| `s05_modality_conversion` | `03_conversion_dataset` | MRI and CSF modelling tables, aligned to the same split |
| `s06_individual_models` | `06_individual_models` | the five fitted models, fusion blocks concatenated at load time: AUC, confidence quadrants, per-model workbooks |
| `s07_feature_selection` | `06_individual_models` | non-zero coefficients and fitted weights per model |
| `s08_selection_matrix` | `08_selection_matrix` | which features survive in which of the five models |
| `s09_cross_validation` | `09_cross_validation` | twenty resampled stratified 70/30 partitions, λ re-selected inside each |
| `s10_modality_handoff` | `10_modality_handoff` | the **swapping** chain MMSE → MRI → CSF on a 50/50 split |
| `s11_fusion_handoff` | `11_fusion_handoff` | the **accumulating** chain MMSE → MMSE+MRI → MMSE+MRI+CSF |
| `s12_confident_audit` | `10_modality_handoff/confident_audit` | the counterfactual audit of the patients a cheaper model kept |

Stages 10 and 11 differ only in their chain, so the comparison between swapping and
accumulating is a comparison between two strategies rather than between two samples of
patients.

## Modules

| Module | Contents |
|---|---|
| [`clg_lasso.py`](src/adniuq/clg_lasso.py) | the CLG-Lasso classifier: MAP logistic regression under independent Laplace priors, fitted by cyclic coordinate descent with a trust region. The two rules at the non-differentiable point of the penalty are what produce exact zeros, and therefore feature selection |
| [`modeling.py`](src/adniuq/modeling.py) | preprocessing fitted on training rows only; λ selection by cross-validated AUC; the confidence definition *c* = max(*p*, 1−*p*) and its two-sided gate; metrics; bootstrap intervals; out-of-fold scoring; the confidence-quadrant plot |
| [`selection.py`](src/adniuq/selection.py) | reporting of retained features and their fitted weights |
| [`features.py`](src/adniuq/features.py) | modality feature definitions — the nested MMSE items/domains/total, FreeSurfer column suffixes, ICV normalisation, coverage filtering |
| [`paths.py`](src/adniuq/paths.py) | every input pattern and output location in one place; nothing else builds a path |
| [`io.py`](src/adniuq/io.py) | CSV / Excel writers, and the upsert used so re-running a stage updates its row |
| [`cli.py`](src/adniuq/cli.py), [`run.py`](run.py) | stage dispatch and the `all` pipeline order |

## What is committed, and what is not

`outputs/` is committed **selectively**. Tracked artefacts are the figures and the aggregate
tables — model results, cross-validation summaries, feature-selection workbooks, audit
summaries. These describe models, not people.

Everything keyed by patient identifier is untracked: the baseline, tri-modal and conversion
tables, per-patient predictions, splits and audit rows. Those are ADNI records, and
redistributing them is not permitted. `.gitignore` denies the whole `outputs/` tree by default
and re-includes named artefacts, so a new patient-level file produced by a later run stays
untracked without anyone having to remember to exclude it. **Before adding an exception,
confirm the file has no `RID` column and no per-patient sheet.**

The dissertation itself — LaTeX sources, built PDFs, drafts and format material — lives under
`dissertation/` and is not published here.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── run.py                          entry point:  python run.py <stage>
├── src/adniuq/
│   ├── cli.py  paths.py  io.py  features.py
│   ├── clg_lasso.py  modeling.py  selection.py
│   └── stages/                     s01 … s12, in execution order
└── outputs/                        figures and aggregate tables only
```
