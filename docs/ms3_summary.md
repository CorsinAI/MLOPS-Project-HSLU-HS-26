# MS3 Summary — NegativeHours

Corsin Hidber · HSLU MLOps HS26 · `CorsinAI/MLOPS-Project-HSLU-HS-26`

## 1 What I achieved in this milestone

**What works now that did not before**

- Training, inference and the feature pipeline run on a schedule and share one
  code base. Google Cloud Scheduler starts inference daily at 11:10 Berlin, the
  label refresh at 13:30 and retraining on Sundays at 15:00. GitHub cron is no
  longer used. 
- Training fits LightGBM on a rolling window (364 days train, 56 validation, 56
  holdout), scores it against two baselines (same hour D-1 and D-7), and
  registers it in the Hopsworks Model Registry only if it passes the promotion
  gate. Runs are logged to MLflow on DagsHub.
- The first run on GitHub (47075401569) registered `neghour_lgbm` version 2;
  the first run logged to DagsHub (47220688728) registered version 3.
- Inference rebuilds tomorrow's features after the 10:00 cut-off, predicts every
  hour and stores `predicted_at` and `on_time`. The first scheduled run (47089147906)
  stored 24 on-time predictions for 2026-12-04. It ran at 11:45, not 11:10,
  because the scheduler was still being set up and needed a few fixes first;
  from then on it runs at 11:10.

**Key decisions, and why**

- Feature rows are frozen at gate closure (12:00 Berlin on D-1) and store
  `fetched_at`, so training sees the row the forecast used.
- Rolling window with weekly retraining; the test year is used once, not for
  model choice. In quiet seasons validation and holdout grow until each holds 20
  negative hours.
- Promotion gate for now: PR-AUC ≥ 0.60 and F1 ≥ best baseline + 0.05. The
  proposal targets (0.75, + 0.10) stay the goal and are reported every run.
- Cloud Scheduler instead of cron, because cron started runs hours late.

**Look at first:** `src/neghour/pipelines/training_pipeline.py`,
`src/neghour/pipelines/inference_pipeline.py`, `docs/scheduling.md`,
`docs/ms3_seasonality.md`, `docs/proposal_addendum.md`.

**What it cost**

- Features version 1 had to be replaced: version 2 was backfilled from
  2024-01-01 (25,488 rows).
- The test year misses both proposal targets narrowly: PR-AUC 0.622, F1 margin +0.097.
  The first holdout held only 20 negative hours, so its PR-AUC of 0.930
  proves little.
- Probabilities run too high (mean 0.077 against 0.054 observed). Monitoring is
  planned, not built. SMARD has no prices for 2026-11-21, so that day has no
  label.

## 2 Response to MS2 reviews

**A1 · Stored rows are rewritten after the cut-off — Changed** (ad1389a,
9125671), also B1 · A feature row for day D is frozen at gate closure, 12:00
Berlin on D-1, not at 10:00, because inference rebuilds it between 10:00 and
12:00 and predicts from it. Rows are frozen complete or not, rather than
calling `without_complete_stored_rows()` on every run (A's suggestion), because a
row repaired later would again be cleaner than what serving saw. Each row stores
`fetched_at`, the time its run downloaded the sources: one time per row, not per
source, since all sources are fetched in the same run. Stored against reloaded
values differ in 1 of 1,177 hours (`scripts/compare_reload.py`); a comparison
through Delta time travel was not done.

**E1 · A start time you control — Changed** (9125671, cc0da98, 8d46b2d), also
A2, B2 · Of 83 cron runs, 22 % started before 10:00 Berlin and 5 % between
10:00 and 12:00 (`scripts/schedule_report.py`). Cloud Scheduler now starts
inference at 11:10 (`docs/scheduling.md`). It refuses to start before the
cut-off and marks a forecast after 12:00 as late. The test of planned cron slots
is replaced by these measured start times; each feature run logs its real start, and
each forecast stores `predicted_at`.

**E8 · Seasonality — Changed** (89022a9, d47bb69) · Every run reports PR-AUC and
recall per season, day and night, weekday and weekend, against both baselines.
LightGBM has the highest PR-AUC in every scored segment; it is weakest on
weekdays and at night. Probabilities run too high above 0.2; the threshold is
not affected. Tables and rerun: `docs/ms3_seasonality.md`.

**B3 · Runs can overlap — Changed** (63857f5) · Feature workflows share one
concurrency group and never cancel a running job. Whether the lock timeout in
run 41920298746 came from an overlap is not established; I do not claim it.

**E2 · Visible failures, wider retries — Changed** (22b1e2e, 63857f5) · Hopsworks
calls retry on server errors, dropped connections, timeouts and I/O errors. A
failed run opens a GitHub issue; the README has badges.

**E3 · Cost of the forecast vintage — Not yet** · Building the full architecture
took priority over optimising the model. The comparison of `_previous_day1` and
`_previous_day2`, on the hours where `_previous_day1` is safe, will follow
together with the model improvements once the orchestration is complete.

**E4 · The proxy drifts — Changed** (`README.md`, "Monitoring plan") · Capacities
stay fixed, so nothing is fitted and nothing can leak. Weekly retraining limits
the drift, which is named as a monitoring signal. Monitoring is not built yet.

**E5 · Smaller steps, own the design — Partly** · I understand and will prepare appropriately.

**A3 · No ms2 tag — Changed** (tag `ms2`), also B4 · The MS2 hand-in commit
8d0e0c6 is tagged `ms2`; this hand-in is tagged `ms3`.

**E6 · Stubs — Changed** (89022a9, cc0da98, 888d265) · Training and inference
are built and scheduled. The dashboard placeholder and the empty notebook are
removed.

**Response to E7 (originality) - addressed:** I have found the projects.
I looked at those (with the exception of the no longer public repo) and saw that they were price predictions. 
Which is different to my project, albeit only slightly, since its classification.
Thank you for pointing out the similar works for it has given me a few new ideas for improvements.
