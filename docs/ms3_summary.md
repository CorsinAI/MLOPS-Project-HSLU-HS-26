# NegativeHours: Milestone 3 summary

Corsin Hidber · HSLU MLOps HS26 · Repo: `CorsinAI/MLOPS-Project-HSLU-HS-26`

> **DRAFT written with Claude Code on 2026-12-03.** Facts are taken from the repo,
> the owner's decision notes and the GitHub run history. Every `[OWNER: ...]` marks a part
> only the owner can write or confirm. Remove this box before the hand-in.

## 1. Summary of the milestone

### What a reviewer should look at first

Start with `docs/ms3_summary.md`, then these key files:

1. **Training:** `src/neghour/pipelines/training_pipeline.py`, `.github/workflows/weekly_training.yml`
2. **Models and baselines:** `src/neghour/models/lgbm_model.py`, `src/neghour/models/baselines.py`
3. **Registry and tracking:** `src/neghour/models/registry.py`, `src/neghour/tracking.py`
4. **Inference:** `src/neghour/pipelines/inference_pipeline.py`, `.github/workflows/inference.yml`
5. **Frozen feature rows:** `src/neghour/pipelines/feature_pipeline.py`
6. **Scheduling:** `docs/scheduling.md`
7. **Changes to the proposal:** `docs/proposal_addendum.md`
8. **Seasonality and calibration (E8):** `docs/ms3_seasonality.md`

### What works now

Three pipelines run on GitHub Actions and share one code base: features,
training and inference. Google Cloud Scheduler starts inference every day at
11:10 Berlin, a label refresh at 13:30, and retraining on Sundays at 15:00. The
GitHub cron of the feature pipeline was removed on 2026-12-03, after the first
runs from Cloud Scheduler, so no workflow depends on GitHub cron any more.

The training pipeline trains LightGBM on a rolling window: 364 days to train, 56
for early stopping and the threshold, and the newest 56 days as a holdout. The
holdout decides promotion. It scores LightGBM against two baselines (same hour
yesterday, same hour last week) and reports scores per season, day and night,
weekday and weekend. A promoted model is registered in the Hopsworks Model
Registry. Runs are logged to MLflow on DagsHub; the secret for that was set on
2026-12-03, after the first run, so the next training run is the first one there.

The first training run on GitHub (run 47075401569, 2026-12-03) registered
`neghour_lgbm` version 2. On its holdout LightGBM reached PR-AUC 0.930 and F1
0.766; the best baseline reached F1 0.333.

Inference rebuilds tomorrow's features after the 10:00 cut-off, predicts every
hour, and stores the result in `neghour_predictions` with `predicted_at` and
`on_time`. It refuses to start before the cut-off, and a late run never replaces
an on-time prediction.
The first inference run started by Cloud Scheduler (run 47089147906, 2026-12-03)
started at 11:45 Berlin and finished at 11:47. It used `neghour_lgbm` version 2,
stored 24 predictions for 2026-12-04, all on time and without missing inputs, and
predicted no negative hour. The first label refresh started by Cloud Scheduler
(run 47106208754) started at 13:30 Berlin the same day.

### Key decisions

- **Frozen rows:** a feature row for day D is frozen at gate closure, 12:00 Berlin
  on D-1, and stores `fetched_at`. Training sees the row the forecast used.
- **Rolling window:** retraining uses recent data; the test year is used once.
- **Quiet seasons:** validation and holdout grow a week at a time until each holds
  20 negative hours.
- **Promotion gate:** PR-AUC ≥ 0.60 and F1 ≥ best baseline + 0.05 for now. The
  proposal targets (0.75 and + 0.10) stay the goal and are reported every run.
- **Scheduler:** Google Cloud Scheduler, because GitHub cron started runs hours
  late.
- **Imbalance:** `scale_pos_weight`, no upsampling.

**Known limits:** the out-of-time evaluation on the test year (Jul 2025 to Jun
2026) gave PR-AUC 0.622 and an F1 margin of + 0.097, so both proposal targets
are missed narrowly. The holdout of the first GitHub run held only 20
negative hours, so its scores (PR-AUC 0.930) are not evidence that the targets
are reached. Probabilities run too high: mean 0.077 against an observed
rate of 0.054. Monitoring is planned, not built. The E3 vintage comparison
is not done. SMARD has no prices for 2026-11-21, so that day has no label.

## 2. Response to reviews

Working notes for each point are in `docs/ms3_review_responses.md`.

**Response to A1 (also B1):** A stored feature row for day D is frozen at gate
closure, 12:00 Berlin on D-1, and never rewritten after that. Gate closure is
the reference because inference rebuilds the row between 10:00 and 12:00 and
predicts from it. Each row stores `fetched_at`, so a row rebuilt later is visible.
Stored version 1 against a fresh reload differs in 1 of 1,177 hours (0.1 %).
Features version 2 was backfilled: 25,488 rows, 0 after the cut-off.
Status: Changed. Commits ad1389a, 9125671.

**Response to E1 (also A2, B2):** Of 83 scheduled GitHub runs, only 5 % started
between 10:00 and 12:00 Berlin. Inference therefore has no cron. Google Cloud
Scheduler calls it by `workflow_dispatch` at 11:10 Berlin. The pipeline refuses
to start before the cut-off and marks a prediction after 12:00 as late.
Status: Changed. Commits 9125671, cc0da98.

**Response to E8 (seasonality):** Every training run reports PR-AUC and recall
per season, day (08:00 to 17:59 Berlin) and night, weekday and weekend, for
LightGBM and both baselines, plus a calibration table. The full test-year
result (Jul 2025 to Jun 2026) and how to rerun it are in
`docs/ms3_seasonality.md`. Negative hours occur mostly in daytime (439 of 475),
in spring (233) and at weekends (11.3 % of hours against 3.1 % on weekdays);
winter has 9, so it is counted, not scored. LightGBM has the highest PR-AUC in
every scored segment, for example 0.640 against 0.162 (NaiveYesterday) in
autumn. It is weakest on weekdays (0.484) and at night (0.186, 36 negative
hours). With `scale_pos_weight` the probabilities run too high above 0.2: mean
0.077 against an observed rate of 0.054. The yes or no threshold is tuned on
validation and is not affected; the probabilities are to be calibrated before
the app shows them.
Status: Changed. Commit 89022a9. File: `docs/ms3_seasonality.md`.

**Response to B3:** The feature workflows share one concurrency group and never
cancel a running job.
Status: Changed. Commit 63857f5.

**Response to E2 (failures):** Hopsworks calls retry on server errors, dropped
connections, timeouts and storage I/O errors. A failed run opens a GitHub issue.
The README shows status badges.
Status: Changed. Commits 22b1e2e, 63857f5.

**Response to E3 (forecast vintage):** [OWNER: not done yet; say whether it
follows in MS4.]
Status: Not yet.

**Response to E4 (proxy drift):** Wind and solar capacities stay fixed at
end-2024 values (`src/neghour/config.py`), so nothing is fitted and nothing can
leak from later periods. The drift is limited in two ways. The model is
retrained every week on the last 364 days, so it relearns what a proxy value
means at current capacity. And the raw forecasts (`wind_100m`, `irradiance`)
and measured output (`wind_d2`, `solar_d2`) are features too, and they carry
the growth. The drift is named as a monitoring signal: a rising population
stability index (PSI) of `residual_load_proxy`, compared with the same months
of the training window, because the proxy also shifts with the season. The
monitoring itself is not built yet.
Status: Changed. Files: `README.md`, "Monitoring plan";
`src/neghour/features/build.py`.

**Response to E5 (smaller steps, own the design):** [OWNER: own words.]

**Response to A3 (ms2 tag, also B4):** [OWNER: run
`git tag -a ms2 8d0e0c6 -m "MS2 hand-in"` and `git push origin ms2`, then
write the response.]
Status: Not yet.

**Response to E6 (stubs):** Training and inference are built. `app/app.py` and
the notebook `notebooks/01_data_exploration.ipynb` remain.
Status: Partly. Commits 89022a9, cc0da98.

**Response to E7 (originality):** [OWNER: one sentence, after checking the four
KTH ID2223 projects the editors named.]
Status: Not yet.

[OWNER: check this list against the official MS3 brief and add anything it asks
for that is missing here.]
