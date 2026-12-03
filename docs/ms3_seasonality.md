# Seasonality and calibration on the test year (review point E8)

The MS2 editorial asked (E8, MS1 point E2): report PR-AUC and recall per season,
for day and night hours and for weekdays and weekends, against both baselines,
so it is visible when negative hours occur and where the model adds something;
and check that the predicted probabilities still match the observed rate, since
the positive class is weighted with `scale_pos_weight`.

This page holds the full result of the out-of-time evaluation.

## The run

- Test year: 2025-07-01 to 2026-06-30, 8,760 hours, 475 negative (5.4 %).
- Model trained on 2024-02-17 to 2024-12-31; early stopping and the yes or no
  threshold (0.26) on 2025-01-01 to 2025-06-30.
- Baselines: NaiveYesterday (same hour on D-1) and NaiveLastWeek (same hour on
  D-7).
- First run on 2026-11-26 at commit 89022a9, on features version 1. Rerun
  read-only on 2026-12-03 at commit 8d46b2d, on features version 2, to record
  the full tables. Both runs gave the same scores. Nothing was tuned or changed
  after either run; the test year is not used to choose models.

## Definitions

- Seasons: winter Dec to Feb, spring Mar to May, summer Jun to Aug, autumn Sep
  to Nov.
- Day: delivery hours 08:00 to 17:59 Berlin. Night: all other hours.
- Weekend: Saturday and Sunday. Holidays count as weekdays here.
- A segment with fewer than 10 negative hours is counted, not scored.
- Recall depends on the threshold. The baselines have no threshold, so PR-AUC
  is the fair comparison across models.

## Overall

| Model | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| LightGBM | 0.622 | 0.590 | 0.466 | 0.804 |
| NaiveYesterday | 0.270 | 0.493 | 0.493 | 0.493 |
| NaiveLastWeek | 0.135 | 0.313 | 0.307 | 0.320 |

## Per segment

Each cell lists LightGBM / NaiveYesterday / NaiveLastWeek.

| Segment | Hours | Negative | Rate | PR-AUC | Recall |
|---|---|---|---|---|---|
| Spring | 2,207 | 233 | 10.6 % | 0.743 / 0.400 / 0.205 | 0.785 / 0.601 / 0.352 |
| Summer | 2,208 | 125 | 5.7 % | 0.642 / 0.209 / 0.173 | 0.912 / 0.416 / 0.432 |
| Autumn | 2,185 | 108 | 4.9 % | 0.640 / 0.162 / 0.063 | 0.759 / 0.370 / 0.148 |
| Winter | 2,160 | 9 | 0.4 % | not scored | not scored |
| Day | 3,650 | 439 | 12.0 % | 0.653 / 0.325 / 0.193 | 0.829 / 0.517 / 0.346 |
| Night | 5,110 | 36 | 0.7 % | 0.186 / 0.043 / 0.007 | 0.500 / 0.194 / 0.000 |
| Weekday | 6,264 | 193 | 3.1 % | 0.484 / 0.246 / 0.045 | 0.658 / 0.617 / 0.140 |
| Weekend | 2,496 | 282 | 11.3 % | 0.704 / 0.356 / 0.253 | 0.904 / 0.408 / 0.443 |

## What it shows

- **When negative hours occur:** mostly in daytime (439 of 475), in spring
  (233), and at weekends (11.3 % of weekend hours against 3.1 % of weekday
  hours). Winter has almost none (9).
- **Where the model adds something:** LightGBM has the highest PR-AUC in every
  scored segment, two to four times NaiveYesterday in summer and autumn. The gap
  is smallest in recall on weekdays (0.658 against 0.617), where yesterday's
  pattern often repeats.
- **Where it is weak:** weekdays (PR-AUC 0.484) and night (0.186, from only 36
  negative hours). Winter cannot be judged.

## Calibration

Mean predicted probability 0.077 against an observed rate of 0.054 (Brier score
0.0341). Per bin of predicted probability:

| Predicted | Hours | Mean predicted | Observed rate |
|---|---|---|---|
| 0 to 0.05 | 7,337 | 0.006 | 0.003 |
| 0.05 to 0.1 | 286 | 0.071 | 0.094 |
| 0.1 to 0.2 | 230 | 0.146 | 0.130 |
| 0.2 to 0.3 | 135 | 0.247 | 0.156 |
| 0.3 to 0.5 | 181 | 0.397 | 0.249 |
| 0.5 to 0.7 | 158 | 0.601 | 0.386 |
| 0.7 to 1.0 | 433 | 0.864 | 0.621 |

Below 0.2 the probabilities roughly match. Above 0.2 they run too high: hours
scored 0.7 or more were negative 62 % of the time, at a mean score of 0.86.
This is the expected effect of `scale_pos_weight`. The yes or no decision uses
the threshold tuned on validation, so it is not affected. The probabilities
are not calibrated yet; that is needed before the app shows them as
percentages.

Every training run reports the same tables for its holdout (GitHub step summary
and MLflow).

## How to rerun

Read-only: reads features and labels from Hopsworks, logs nothing, registers
nothing. Works on Windows, because it does not write.

```bash
uv sync --frozen --extra dev --extra train
cp .env.example .env   # set HOPSWORKS_HOST, HOPSWORKS_PROJECT, HOPSWORKS_API_KEY
uv run --frozen python -m neghour.pipelines.training_pipeline --mode evaluate --dry-run
```

It prints the overall scores, the segment table and the calibration table, and
takes under a minute after the dependencies are installed. The training and
test windows are fixed in `src/neghour/pipelines/training_pipeline.py`
(`OOT_*`), so the result is the same on every rerun while the stored data stays
the same.

On GitHub: Actions → Weekly training → Run workflow → mode `evaluate`. The
tables appear in the step summary. This run is not a dry run, so it is also
logged to MLflow on DagsHub.

The code: `segment_table()`, `calibration_table()` and `calibration_summary()`
in `src/neghour/pipelines/training_pipeline.py`.
