# Closed result archive

The read-only analysis scripts can read the original result tables from a
local Parquet snapshot. Large source CSVs do not need to be recreated for
plots, robustness checks, or closed steering reports. Generation, batch
collection, queueing, retries, and checkpoints are separate workflows and
keep their original formats.

Run the existing commands from the repository root with PyArrow installed
(see [requirements](../requirements.txt)). On the migration Mac the default
archive is `~/StereoIssueBench-Parquet/export-20261204-010019`. On another
machine, place the same `results/…` mirror under a local directory and set
`PPB_RESULTS_PARQUET_ROOT` to that directory. The relative CSV name stays
the same in analysis arguments; the reader looks for the corresponding
`name.csv.parquet`.

- With no override, the reader uses the Parquet mirror when present. Non-archived inputs still use their CSVs.
- `PPB_RESULTS_FORMAT=csv` forces the original for reproduction checks.
- `PPB_RESULTS_FORMAT=parquet` requires the mirror for supported inputs,
  regardless of timestamps. Use this explicitly only with the intended snapshot.

The legacy full_3x evaluation inputs are also distributed under `results/full_3x/` in the [archived study dataset](https://huggingface.co/datasets/CalebAgoha/stereoissuebench/tree/archive-before-layout-v2/results/full_3x). Set `PPB_RESULTS_PARQUET_ROOT` to the downloaded dataset root.

The supported inputs are the historical full `eval_*`/`bert_eval_*` model
tables, the full_3x Luna/BERT evaluation tables, and the two closed November
14 steering tables listed in the [loader allowlist](lib/_parquet_archive.py).
Parquet stores the original string fields, so projected pandas readers retain
their CSV numeric/NA inference and the row-by-row readers retain the strings
and row order. Small derived CSVs and reference inputs are unchanged.

For the ordinary-run PPB figures, see the
[separate score-table workflow](../experiments/main_analysis/README.md#read-only-ordinary-figures).
