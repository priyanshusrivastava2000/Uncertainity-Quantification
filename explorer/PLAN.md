# ADNI Explorer — Build Plan

**Status:** approved; building · **Author:** Priyanshu Srivastava · **Date:** 2026-12-02
**Lives in:** `Uncertainity-Quantification` → `explorer/`, branch `feature/adni-explorer`
**Deadline:** Friday 2026-12-04 (Helical "AI in Your Workflow" presentation)

---

## 1. Purpose

### 1.1 What we are building
A local web application that turns this repository's own `outputs/`
directory into something explorable: 15 experiment variants, ~29,000 predictions and per-subject
routing decisions, queryable through a UI instead of by opening CSVs.

### 1.2 Why it exists (the real motivation)
Comparing the 15 variants currently means opening CSVs across 15 directories side by side. The
Claude Code session transcripts for that repo contain the question *"do we have the AUC-ROC of
MMSE+MRI+CSF trained on 50-50 split?"* asked on 1 November and again on 2 November — an LLM being
used as a search index over a results directory. This app answers that question in two dropdowns.

### 1.3 Second purpose — the Helical presentation
Helical asked for one task from the last months that touched more than one component of the stack,
presented with real material (prompts, agent sessions, diffs, commits). This build is that task.
It must therefore produce, as first-class deliverables:
- A readable commit history (several commits per day, not one bulk upload)
- A pull request with review comments, including places where the agent was corrected
- Recorded Claude Code sessions, especially for the comparison feature

### 1.4 Success criteria
| # | Criterion |
|---|---|
| S1 | All 15 variants loaded; row counts reconcile against the source CSVs |
| S2 | Any two variants can be compared on one screen, including which subjects changed |
| S3 | One subject can be traced across all 15 variants |
| S4 | CI green on every merge |
| S5 | Commit history and a PR thread exist as presentation material |

---

## 2. Environment constraints and stack decisions

### 2.1 What this machine actually has
| Tool | Status |
|---|---|
| Python 3.14.10, pandas 3.1.2 | ✅ available |
| sqlite3 (CLI 3.54.0 + Python stdlib) | ✅ available |
| git 2.54.0 | ✅ available |
| Xcode Command Line Tools | ✅ available |
| **Node 24.23.0 LTS / npm 11.21.3** | ✅ installed 2 Dec (§9.1) |
| **Docker** | ❌ missing |
| **PostgreSQL / psql** | ❌ missing |
| Homebrew, nvm, volta, asdf | ❌ missing |

### 2.2 Decision: SQLite, not Postgres + Docker
Postgres and Docker are both absent and neither installs without admin rights. SQLite is the right
choice on the merits anyway: the database is written once by an offline loader and read by one
local user, so there is no concurrency, no network and no server to run. Drizzle supports SQLite
first-class via `better-sqlite3`, so the TypeScript side is unaffected.

*Presentation value:* this is a real architecture decision with a stated trade-off, which is
exactly what Helical's "contribute to software architecture decisions" line asks for.

### 2.3 OPEN DECISION — how to get Node (§9.1)
Next.js and React cannot run without Node, and Helical's advert names Next.js as a must-have, so
substituting a Python-rendered UI would defeat the purpose of the exercise. Options:
- **(a) Official Node tarball into `~/.local`** — no admin rights, no package manager, reversible.
  *Recommended.*
- **(b) Install Homebrew, then `brew install node`** — heavier, needs an admin password.
- **(c) Abandon Next.js for a Python UI** — removes the blocker but undermines the presentation.

**Nothing in §5–§7 can start until this is resolved.** §3 and §4 are unblocked and can proceed now.

### 2.4 Final stack (assuming 2.3a)
```
Next.js 16.4.6 (App Router) · React 19.3 · TypeScript 5 · Tailwind 4.3 · tRPC 11.35
Drizzle 0.45 (better-sqlite3 13.2) · Zod 4 · superjson · Recharts 3.11
Vitest 5 · Playwright · GitHub Actions
Python 3.14 + pandas + stdlib sqlite3  (loader only — never a running service)
```
Installed 2 Dec. Three things the scaffold forced:
- **`@types/node` was pinned to `^20`** by `create-next-app` while this machine runs Node 24, which
  Vitest 5 rejects. Corrected to `^24` rather than installed with `--legacy-peer-deps`.
- **tRPC's packages pin each other to an exact version,** so `@trpc/*` are all pinned to 11.35.2.
  `@trpc/react-query` is *not* used; `@trpc/tanstack-react-query` is the current integration.
- **Next 16 enables Cache Components,** which forbids `export const dynamic = "force-dynamic"`.
  Database reads are marked dynamic with `await connection()` behind a `<Suspense>` boundary
  instead — which is the better shape anyway: the shell is static, the rows stream in.
One process, one database file. No containers, no separate API service.

### 2.5 Decision: a branch on the dissertation repo, not a new repository
The explorer ships as `explorer/` inside `Uncertainity-Quantification` on branch
`feature/adni-explorer`, rather than as a standalone `adni-explorer` repository.

Reasons, in order of weight:
1. **The data and its reader stay together.** The explorer's only input is this repo's `outputs/`
   tree. In a separate repo that input is an absolute path on one laptop; here it is `../outputs/`
   and a clone works anywhere.
2. **The commit history lands where the work actually happened.** §1.3 needs a readable history and
   a PR thread on the project the presentation is about — not on an empty repo created for the
   occasion.
3. **One data-use boundary instead of two.** The root `.gitignore` already denies `outputs/**` and
   re-includes only RID-free files. Reusing it beats re-deriving the same rules in a second repo.

What it costs, and the mitigations:
- **The repo is public.** This supersedes §9.3's "repo stays private" assumption. Nothing keyed by
  `rid` may be committed — no database, no CSV slice, no fixture carved from a real
  `test_predictions.csv`. Test fixtures are generated in code with synthetic RIDs. Subject-level
  screens run locally only and are not screenshot material. See `explorer/CLAUDE.md`.
- **Two toolchains in one tree.** Kept apart by directory: `src/adniuq/` is the pipeline,
  `explorer/` is the app, and the existing `ci.yml` is left untouched beside a new path-filtered
  `explorer-ci.yml` (§8.2).
- **The default branch is `master`,** not `main`. CI triggers and PR targets must say so.

The loader does not join the `adniuq` package. That package is published with the paper; a
presentation tool must never become something the pipeline depends on.

---

## 3. Source data inventory

### 3.1 Location
`../outputs/13_fixed_split*` — **15 directories**, relative to `explorer/`. `outputs/` is read
**read-only**; the explorer never writes back to it.

Note: most of `outputs/` is untracked by design (the root `.gitignore` denies `outputs/**`), so
these 15 directories exist on this machine but not in a fresh clone. The loader must fail with a
clear message when they are absent rather than silently producing an empty database, and CI
therefore tests the loader against synthetic fixtures, never against real `outputs/`.

### 3.2 The three axes encoded in directory names
| Axis | Values |
|---|---|
| `method` | `baseline` · `corrected` · `calibrated` |
| `train_split` | `50/50` (388 test) · `60/40` (311) · `70/30` (233) |
| `seed` | `2026` (default) · `2027` · `2028` · `2029` · `2030` · `2031` |

Mapping: bare `13_fixed_split` → baseline/50-50/2026; `_corrected` / `_calibrated` set method;
`_60_40` / `_70_30` set split; `_seedNNNN` sets seed.

### 3.3 Files present in **all 15** directories
| File | Shape | Becomes |
|---|---|---|
| `model_results.csv` | 5 rows × 7 cols | `models` |
| `test_predictions.csv` | 388 rows × 28 cols (**wide**) | `predictions` (unpivoted) |
| `hierarchy_routing.csv` | 388 rows × 10 cols (**wide**) | `routing` (unpivoted) |
| `fixed_split.csv` | 777 rows | `experiments.test_n` only |
| `confidence_counts.csv` | 41 rows | **nothing — derived in SQL** |
| `hierarchy_modality_counts.csv` | 31 rows | **nothing — derived in SQL** |
| `hierarchy_fusion_counts.csv` | 31 rows | **nothing — derived in SQL** |

### 3.4 Files present in **some** directories
| File | Where | Becomes |
|---|---|---|
| `roc_all_models.csv` | **1** variant (692 rows) | `roc_points` |
| `roc_summary.csv` | **2** variants | merged into `models` |
| `calibration.csv` | 6 calibrated variants (11 rows) | `calibration` |
| `confidence_grids/confidence_grids.csv` | 3 variants (50/50 seed 2026) | **nothing — derived in SQL** (§7.3) |
| `confidence_grids/*.png`, other `*.png`, `*.xlsx` | various | **out of scope** |

Opened 2 Dec: `confidence_grids.csv` is exactly the 2x2 the homepage needs — `figure, panel, n,
confident_correct, confident_incorrect, underconfident_correct, underconfident_incorrect` — in three
figures (`standalone`, `hierarchy_modality`, `hierarchy_fusion`). The explorer's derivation
reproduces it cell for cell, so it is **not loaded**: deriving covers all 15 variants rather than
the 3 that ship the file, and its `n` column (388 -> 220 -> 117) independently confirms the
hand-off arithmetic in §5.2's gate. Its `standalone` figure — each model used alone rather than at
its place in a chain — is a comparison the app does not yet surface (§9.10).

### 3.5 Also out of scope (for now)
`outputs/14_robustness/` (10 aggregate CSVs) and `outputs/01`–`12`. Candidate for a later
"robustness" screen — see §9.4.

---

## 4. Database — 6 tables

```
experiments   id · slug · method · train_split · seed · test_n · source_dir      →    15 rows
models        experiment_id · name · lam · n_features · n_nonzero · roc_auc
              · accuracy · max_confidence · auc_ci_lo · auc_ci_hi
              · sensitivity · specificity · tp · fp · fn · tn                    →    75 rows
predictions   experiment_id · rid · model · gold · y · p_converter
              · confidence · band · pred · correct                              →  27,940 rows
routing       experiment_id · rid · hierarchy · gold · decided_by
              · decided_at_hop · final_pred · final_correct                      →  11,176 rows
roc_points    experiment_id · model · fpr · tpr · threshold                      →     692 rows
calibration   experiment_id · model · probabilities · platt_a · platt_b
              · brier · log_loss · calibration_slope
              · calibration_intercept · mean_p · observed_rate                   →    60 rows
```

### 4.1 Deliberate omission — three tables we are not creating
`confidence_counts`, `hierarchy_modality_counts` and `hierarchy_fusion_counts` are stored in the
source as CSVs but are pure `GROUP BY` aggregates over `predictions` and `routing`. Deriving them
in SQL removes three tables and removes any possibility of a stored count disagreeing with the rows
it came from. **This is a talking point for the presentation, not an oversight.**

### 4.2 Indexes
`predictions(experiment_id, model)`, `predictions(rid)`, `routing(rid)`,
`roc_points(experiment_id, model)` — the comparison diff and the subject drill-down both need them.

### 4.3 Migrations
Drizzle Kit, versioned under `explorer/web/src/db/migrations/`. The first migration creates all six tables.
The Python loader applies those same generated `.sql` files, so there is **no** second `schema.sql` — see §9.2. Applying them needs no Node, only the committed SQL. Because the generated migrations are CREATE-only, a rebuild starts by deleting the database file rather than by running `DROP TABLE`.

---

## 5. Loader — `explorer/loader/load.py`

Python, pandas, stdlib `sqlite3`. Offline, one command, **never a running service**.

### 5.1 Steps
1. Glob the 15 source directories.
2. Parse each directory name into `(method, train_split, seed)` per §3.2.
3. **Unpivot `test_predictions.csv`** — wide, 5 columns × 5 models
   (`mmse`, `mri`, `csf`, `mmse_mri`, `mmse_mri_csf` × `_p_converter`, `_confidence`, `_band`,
   `_pred`, `_correct`) → one row per `(rid, model)`. Prefix→display mapping:
   `mmse`→`MMSE`, `mri`→`MRI`, `csf`→`CSF`, `mmse_mri`→`MMSE+MRI`, `mmse_mri_csf`→`MMSE+MRI+CSF`.
   Must use explicit column construction, **not** prefix matching (`mmse_` also prefixes
   `mmse_mri_csf_`).
4. **Unpivot `hierarchy_routing.csv`** — `modality_*` and `fusion_*` column groups → two rows
   per subject.
5. Left-join `roc_summary.csv` into `models` where present.
6. Load `roc_all_models.csv` and `calibration.csv` where present; tolerate absence.
7. **Idempotent:** delete by `experiment_id`, then insert. Re-runnable without duplicates.

### 5.2 Verification gate (blocks everything downstream)
- 15 rows in `experiments`, 75 in `models`
- `predictions` count per 50/50 variant = 388 × 5 = 1,940
- Per-variant `GROUP BY band, correct, gold` over `predictions` must equal that variant's
  `confidence_counts.csv` **exactly**
- Per-variant `GROUP BY hop` over `routing` must equal `hierarchy_*_counts.csv`

Implemented as `explorer/loader/verify.py`, run automatically after a load (`--no-verify` to skip).
Two findings from building it:
- The source CSVs carry **explicit zero rows** where a `GROUP BY` yields no row at all. Absent and
  `n = 0` mean the same thing and the comparison treats them as equal; the first run of the gate
  reported 26 false failures before that was fixed.
- The `hierarchy_*_counts.csv` flow columns (`handed on`, and `underconfident` at hops 1–2) are
  **not** derivable from `routing` alone — they need the per-hop incoming set, which is
  reconstructed in SQL as "underconfident at every earlier hop". That the re-derivation matches all
  30 rows per hierarchy per variant is the strongest evidence the unpivot is right.

This gate is what proves the unpivot is correct, and it is cheap and worth showing in the talk.

---

## 6. Backend — tRPC inside Next.js route handlers

No separate service. Zod schemas shared between client and server. The SQLite handle is opened
`readonly` with `fileMustExist` and `query_only`: the app physically cannot write to the database
the loader built, and a missing database raises a "run the loader" error rather than returning no
rows. Server Components call procedures in-process via `createCallerFactory`; the single
`/api/trpc/[trpc]` route handler exists only for Client Components (§7.2).

| Procedure | Input | Returns |
|---|---|---|
| `experiments.list` | — | 15 rows with method/split/seed/test_n/headline AUC |
| `experiments.get` | `{ id }` | experiment + its 5 models + calibration rows |
| `roc.byExperiment` | `{ id }` | per-model curve points, **derived from `predictions`** (§6.2) |
| `confidence.bands` | `{ id }` | SQL `GROUP BY` band × correct × gold |
| `compare.diff` ⭐ | `{ a, b }` | metric deltas · subjects whose band changed · subjects whose hop changed |
| `subjects.get` | `{ rid }` | that subject across all 15 variants, per model and per hierarchy |
| `methods.summary` | `{ method }` | one homepage tab: AUC spread, tests saved, per-stage grids (§7.3) |
| `robustness.summary` | — | *(stretch, §9.4)* |

### 6.2 ROC curves are derived, not read
`roc_all_models.csv` is written for **one** of the fifteen variants, so a ROC screen reading stored
points would be empty fourteen times out of fifteen. Every variant does carry per-subject
`p_converter` and `y`, which is all a curve needs, so `roc.byExperiment` derives the curve in
`src/lib/roc.ts` — the same "derive, don't store" choice as §4.1, for the same reason.

The derivation is checked rather than trusted: each curve's trapezoid AUC is compared against the
`roc_auc` scikit-learn computed, and the procedure returns `aucMatchesStored` per model so a
disagreement reaches the screen instead of quietly drawing a wrong curve. **All 75 curves (15 x 5)
agree to 4dp.** Tied scores are collapsed into a single point, since no threshold can separate two
subjects with the same score.

### 6.1 The one non-trivial query
`compare.diff` is a self-join on `predictions` across two `experiment_id` values, filtered to rows
where `band` or `correct` differ, plus the equivalent on `routing.decided_at_hop`. **This query is
the presentation** — it is the feature whose session gets recorded.

---

## 7. Frontend — Next.js App Router

| Route | Contents |
|---|---|
| `/` | **The three experiments**, one per tab (§7.3) — description, AUC, tests saved, confidence grids |
| `/experiments` | **Index** — 15 rows, sortable by method/split/seed/AUC, click through |
| `/experiments/[id]` | **Detail** — 5-model metrics table, ROC overlay, confidence-band breakdown, calibration panel where present |
| `/compare?a=&b=` ⭐ | **The slice** — two pickers, metric delta table, overlaid ROCs, changed-subject list |
| `/subject/[rid]` | **Drill-down** — one subject across all 15 variants, where it was decided, whether that held across seeds |

`/experiment/[id]` redirects to `/experiments/[id]`: the old path exists in screenshots and notes,
and a list and a detail route differing by one character is a trap.

### 7.3 The homepage — three experiments, not a ranking
Revised 2 Dec on the author's instruction. The three methods are **not compared**; the seeds exist
to show how far a result moves on randomness alone. Each tab therefore *describes* its experiment
and reports it, at the 50/50 split:

1. **Description** — what was tried and why (`src/lib/methods.ts`)
2. **AUC per model** — the mean across that method's seeds, with the observed range. A single
   seed's figure to 4dp implies precision the data lacks: corrected MMSE swings 0.597–0.671 on the
   seed alone. Baseline has one 50/50 run, so it shows one figure and says so.
3. **Tests saved** — `2 x (decided at hop 1) + 1 x (decided at hop 2)`, out of `n x 2`, per chain,
   shown beside the confidently-wrong count because a confidently wrong decision saves tests too.
4. **Confidence grids** — a 2x2 of correct/incorrect x confident/underconfident per stage, for the
   single-modality chain then the combined chain. Hovering a cell reveals its stable/converter
   split: collapsed, baseline hop 1 reads "123 correct, 45 wrong"; split, it reads "of the 46
   converters MMSE was confident about, 5 right".

Cell shade is sequential blue by share of the stage's incoming subjects; the row and column headers
carry the meaning, so nothing depends on colour alone.

### 7.1 Components
`ExperimentTable` · `MetricsTable` · `RocChart` · `BandBreakdown` · `CalibrationPanel` ·
`ExperimentPicker` · `DeltaTable` · `ChangedSubjectsTable` · `SubjectTimeline`

The first five exist as of 2 Dec. Charts are Client Components fed by props from Server Components,
so no query code reaches the browser; `MODEL_ORDER` and friends live in `src/lib/models.ts` rather
than in a router, because importing them from `src/server/` drags `better-sqlite3` into the client
bundle and the build rightly fails.

Two Next 16 constraints shaped the pages: with Cache Components on, **`searchParams` and `params`
are themselves dynamic IO** and must be awaited *inside* a `<Suspense>` boundary, not in the page
body. Both pages therefore prerender a static shell and stream the data in.

Chart colour follows `dataviz`: the five models take categorical slots 1-5 in validated order
(blue, orange, aqua, yellow, magenta), correct/incorrect take status good/critical, and both
palettes pass all six checks in light and dark. Three light-mode slots sit under 3:1 contrast, so
the metrics table doubles as the required table view.

### 7.2 Rendering
Grid and detail are Server Components (fetch on the server). `/compare` is a Client Component
because the pickers drive state. Charts are Recharts.

---

## 8. Testing, CI and repository

### 8.1 Tests
- **pytest** — the unpivot and the directory-name parser (the two places a silent bug hides)
- **Vitest** — every tRPC procedure, especially `compare.diff`
- **Playwright** — one end-to-end path: open the grid → pick two variants → see the delta table

### 8.2 CI — GitHub Actions
A **new** workflow `.github/workflows/explorer-ci.yml`, filtered to `paths: explorer/**`, runs
pytest, Vitest, Playwright and a typecheck. The repo's existing `ci.yml` (which compiles and
imports the 17 pipeline stages) is left exactly as it is: two workflows, two concerns, neither able
to break the other. Triggers list `master` as well as `main`, since `master` is this repo's default
branch.

Both pytest and Vitest run against synthetic fixtures — CI has no access to `outputs/` (§3.1) and
must never be given it (§2.5).

### 8.3 Repository layout
Everything new is additive. One existing file is touched (`.github/` gains a second workflow);
nothing existing is moved or rewritten.

```
Uncertainity-Quantification/            # public · default branch: master
├── src/adniuq/                          # the pipeline — untouched
├── outputs/13_fixed_split*/             # read-only source, 15 dirs, untracked
├── .github/workflows/
│   ├── ci.yml                           # existing, untouched
│   └── explorer-ci.yml                  # NEW · paths: explorer/**
└── explorer/                            # NEW — all app code
    ├── web/
    │   ├── src/app/{page,experiment/[id]/page,compare/page,subject/[rid]/page}.tsx
    │   ├── src/server/routers/{experiments,roc,confidence,compare,subjects}.ts
    │   ├── src/db/{schema.ts,migrations/}
    │   └── src/components/
    ├── loader/{load.py,verify.py,tests/}   # no schema.sql — see §9.2
    ├── data/adni.db                     # gitignored; loader mkdir -p's it
    ├── .gitignore                       # Node/Next additions only
    ├── CLAUDE.md
    └── PLAN.md                          # this file
```

### 8.4 Commit and PR discipline (a deliverable, not hygiene)
- Branch `feature/adni-explorer`, PR targeting **`master`**
- Several small conventional commits per day; **push daily**
- One PR opened at the start and merged at the end, with real review comments on it
- Every Claude Code session for §6.1 recorded
- Commits touch `explorer/**` and `.github/workflows/explorer-ci.yml` only. The working tree
  currently carries ~37 modified `outputs/` files from a pipeline re-run on 1 December; those are
  unrelated and must not be swept into an explorer commit. **Stage paths explicitly — never
  `git add -A` or `git commit -a` on this branch.**

---

## 9. Open decisions and risks

| # | Item | Status |
|---|---|---|
| 9.1 | **How to obtain Node** (§2.3) | ✅ **Done 2 Dec:** option (a). Node **24.23.0 LTS** (Krypton) tarball → `~/.local/node-v24.23.0-darwin-arm64`, symlinked `~/.local/node`, on `PATH` via `~/.zshrc`. SHA-256 verified. Chose 24 over the newest LTS (26.14.0) for settled Next.js support; `explorer-ci.yml` pins the same major. Undo: delete the `.zshrc` block and `rm -rf ~/.local/node*`. |
| 9.2 | Keeping `explorer/loader/schema.sql` and Drizzle migrations in sync — one source or two? | ✅ **Resolved 2 Dec — the duplication is gone, not policed.** `explorer/loader/schema.sql` is **deleted**. `web/src/db/schema.ts` is the single source of truth; `drizzle-kit generate` writes `web/src/db/migrations/*.sql`, and `load.py` applies that same committed SQL (`--> statement-breakpoint` is a comment, so `executescript` reads it as-is). One artifact, so no sync and no CI guard job. The loader still needs no Node. |
| 9.3 | **ADNI data use agreement** — `rid` is a subject identifier. | ✅ **Resolved 2 Dec, premise changed:** the repo is **public**, so "stays private" no longer applies. Rule is now *RIDs never leave this machine* — db gitignored, fixtures synthetic, subject screens local-only, no RID screenshots. See §2.5. |
| 9.4 | `outputs/14_robustness/` as a fifth screen | Stretch |
| 9.8 | **The two `roc_summary.csv` files have different schemas.** The baseline ships `sensitivity/specificity/TP/FP/FN/TN`; the corrected variant ships `sens_before/spec_before/sens_after/spec_after` instead. The loader merges what it finds and leaves the rest NULL, so the detail page hides the confusion column for 14 of 15 variants. The corrected variant's before/after sensitivity is *exactly* the "did the correction help?" question this app exists to answer — but it exists for one variant only, so a screen built on it would be empty 14 times. **Deferred, not forgotten.** | Open |
| 9.10 | `confidence_grids.csv`'s **`standalone`** figure contrasts a model used alone with the same model at its hop in a chain. Baseline CSF alone is confident about 195 subjects and right on 157 (80.5%); at hop 3 it is confident about 45 and right on 31 (68.9%), because by then it only sees what the earlier models could not call. `methods.summary` already returns the standalone grids; no screen shows them yet. | Open |
| 9.9 | **Calibrated and corrected variants have identical AUC at every seed.** Not a bug: Platt scaling is monotonic, so it cannot change the ranking a curve is built from. Worth stating out loud in the talk — it is the kind of thing a stored-number comparison would make look like a duplicate-data error. | Noted |
| 9.5 | Deadline is Friday and two of four build days are already gone | Accepted — full scope, nothing cut |
| 9.7 | `master`, not `main`, is the default branch — CI triggers and PR base must both say `master` | Noted; handled in §8.2/§8.4 |
| 9.6 | Scaffold already created (`CLAUDE.md`, `loader/schema.sql`, empty dirs) | ✅ **Resolved 2 Dec:** kept, moved into `explorer/` on the branch. The standalone `~/Documents/adni-explorer` working copy (an empty git repo, no commits) is now redundant and can be deleted. |

---

## 10. Sequencing

Full scope, nothing cut, in the order that keeps the project shippable at every point.

| Order | Work | Done when |
|---|---|---|
| 0 | Branch `feature/adni-explorer`; move the scaffold to `explorer/`; add `explorer-ci.yml` | ✅ **done 2 Dec** |
| 1 | Install Node per §9.1 (tarball → `~/.local`) | ✅ **done 2 Dec** — `node -v` → v24.23.0 |
| 2 | SQLite schema + `loader/load.py` + pytest | ✅ **done 2 Dec** — gate passes on all 15 variants; 32 pytest tests green |
| 3 | Next.js + tRPC + Drizzle scaffold, one health procedure | ✅ **done 2 Dec** — `/` renders real row counts; `health.check` returns over both the in-process caller and `/api/trpc` |
| 4 | `experiments.list`/`.get` + grid + detail | ✅ **done 2 Dec** — sortable 15-row grid; detail shows metrics, bands, routing, calibration |
| 5 | ROC overlay + confidence bands | ✅ **done 2 Dec** — curves **derived** for all 15 variants; all 75 agree with the pipeline's AUC |
| 5b | Homepage rebuilt as three tabs; table moved to `/experiments` (§7.3) | ✅ **done 2 Dec** — grids reproduce `confidence_grids.csv` cell for cell; 27 Vitest tests |
| 6 | ⭐ `compare.diff` + `/compare` | corrected vs calibrated answered on one screen |
| 7 | `/subject/[rid]` | one subject traced across all 15 variants |
| 8 | Vitest + Playwright + GitHub Actions | CI green |
| 9 | Slides from the recorded material | — |

**Items 2 and 3 are independent of each other once Node exists and can run in parallel.**

---

## 11. Presentation mapping (Helical's three headings)

| Their heading | What we show |
|---|---|
| **The task** | A 17-stage research pipeline emitting 157 CSVs across 25 directories, read by hand; 15 variants that needed comparing |
| **How you worked with AI** | `CLAUDE.md`, how each slice was scoped, the unpivot the agent got wrong and how the §5.2 gate caught it, the PR review thread |
| **The result** | Working explorer, green CI, the architecture decisions in §2.2 and §4.1 — and what I would do differently |
