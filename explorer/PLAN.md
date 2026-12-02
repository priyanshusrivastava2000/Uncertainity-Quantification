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
| `confidence_grids/`, `*.png`, `*.xlsx` | various | **out of scope** |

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
| `roc.byExperiment` | `{ id }` | per-model curve points |
| `confidence.bands` | `{ id }` | SQL `GROUP BY` band × correct × gold |
| `compare.diff` ⭐ | `{ a, b }` | metric deltas · subjects whose band changed · subjects whose hop changed |
| `subjects.get` | `{ rid }` | that subject across all 15 variants, per model and per hierarchy |
| `robustness.summary` | — | *(stretch, §9.4)* |

### 6.1 The one non-trivial query
`compare.diff` is a self-join on `predictions` across two `experiment_id` values, filtered to rows
where `band` or `correct` differ, plus the equivalent on `routing.decided_at_hop`. **This query is
the presentation** — it is the feature whose session gets recorded.

---

## 7. Frontend — Next.js App Router

| Route | Contents |
|---|---|
| `/` | **Experiments grid** — 15 rows, sortable by method/split/seed/AUC, click through |
| `/experiment/[id]` | **Detail** — 5-model metrics table, ROC overlay, confidence-band breakdown, calibration panel where present |
| `/compare?a=&b=` ⭐ | **The slice** — two pickers, metric delta table, overlaid ROCs, changed-subject list |
| `/subject/[rid]` | **Drill-down** — one subject across all 15 variants, where it was decided, whether that held across seeds |

### 7.1 Components
`ExperimentTable` · `MetricsTable` · `RocChart` · `BandBreakdown` · `CalibrationPanel` ·
`ExperimentPicker` · `DeltaTable` · `ChangedSubjectsTable` · `SubjectTimeline`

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
| 4 | `experiments.list`/`.get` + grid + detail | a variant can be clicked and read |
| 5 | ROC overlay + confidence bands | curves render; counts match the CSVs |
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
