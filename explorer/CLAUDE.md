# ADNI Explorer

A local web app that turns this repository's `outputs/` tree into something explorable:
15 experiment variants, ~29k predictions, per-subject routing.

Lives at `explorer/` inside the `Uncertainity-Quantification` repository — the same repo that
produces the data it reads. It is not a separate project; it ships on a branch and merges here.

## Why this exists
Comparing the 15 variants meant opening CSVs in 15 directories side by side, or asking an LLM to
find numbers in them. This app answers "did the correction help, or did it just move errors
around?"

## Stack
- **SQLite** (`explorer/data/adni.db`) — local, single-user, read-mostly. Chosen over Postgres
  because the app is read-only after load and has one user; no server or container to run.
- **Loader**: `explorer/loader/load.py` — Python + pandas + stdlib sqlite3. Offline, idempotent,
  not a service.
- **Web**: Next.js (App Router) + TypeScript + Tailwind + tRPC + Drizzle (better-sqlite3).

The loader is deliberately *not* part of the `adniuq` package at `src/adniuq/`. That package is
the dissertation pipeline and is published with the paper; the explorer only reads its output and
must never become something the pipeline depends on.

## Source data
`../outputs/13_fixed_split*` — 15 directories, relative to this one. Read-only: the explorer
never writes back into `outputs/`.

Directory name encodes three axes: method (baseline|corrected|calibrated), train_split
(50/50|60/40|70/30), seed (2026..2031).

## ⚠ This repository is public

`rid` is an ADNI subject identifier and the ADNI Data Use Agreement forbids redistribution.
The root `.gitignore` denies `outputs/**` by default and re-includes only files with no RID
column. The explorer must not weaken that:

- **Never commit anything keyed by `rid`** — no database, no CSV slice, no JSON dump, no fixture
  carved out of a real `test_predictions.csv`.
- **Test fixtures are synthetic.** Generate them in code with made-up RIDs. A fixture that
  reproduces real subject rows is a data-use violation even if the numbers look harmless.
- `explorer/data/` is covered by the root `data/` rule, so the database is ignored wherever it
  lands. Do not add a negation that re-includes it.
- Subject-level screens (`/subject/[rid]`) run locally only. Screenshots of them are not
  publishable material.

## Conventions
- Counts aggregated in SQL (`GROUP BY`), never stored as materialised count tables.
- Loader is re-runnable: deletes by experiment then re-inserts.
- `explorer/data/` is gitignored and therefore absent on a fresh clone — the loader creates it
  (`mkdir -p`) rather than assuming it exists.
- Paths are relative to `explorer/`, never absolute and never `~`-rooted, so a clone works
  anywhere.
