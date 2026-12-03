# Proposal addendum (MS2)

The submitted proposal stays unchanged in `docs/proposal.pdf`. This page records
where the project now differs from it, and why.

| Topic | Proposal says | Now | Why | Review |
|---|---|---|---|---|
| Task | P(price < 0) "+ price"; Figure 1 shows a regressor | Classification only | The decision is yes or no per hour. A second target added confusion. | E2 |
| Label | Price < 0 for hour h | Hourly mean price < 0 from SMARD filter 4169; `n_neg_quarters` also stored | The market clears 15-minute products since 01.10.2025. The hourly mean stays closest to the pre-switch hourly price, so training and test measure the same thing. | E1 |
| Auction | "One price per hour" | 15-minute products since 01.10.2025 | Market change | E1 |
| Times | Mostly no timezone | Europe/Berlin everywhere; storage in UTC | Removes ambiguity, including around clock changes | A2 |
| Run time | Daily run at 10:00 | Cron at 01:17 and 05:17 UTC, plus 12:17 UTC for labels; 10:00 is only the data cut-off | A job starting at 10:00 cannot finish by 10:00, and cron started 4–9 h late | B1 |
| Weather history | Previous Runs "from Jan 2024" | Forecasts begin 2024-01-20, and 100 m wind 2024-02-17; earlier rows stay NaN | Checked against the API | A1 |
| Weather vintage | History 2 days ahead, live latest | `_previous_day2` in both | Same forecast age in training and serving. `_previous_day1` would use post-cut-off runs for later hours. | A1 |
| Weather location | Not stated | Four points, aggregated per variable | Germany's weather differs by region, and so do its wind and solar parks | E2 |
| Publication time | 12:45 | 13:00 rule | SMARD has no per-row timestamp, so the rule stays conservative | A3 |
| Storage | One Hopsworks store | Separate feature and label groups | Labels only exist after the auction; features use only data available by the cut-off | |
| Features | Listed | Adds `load_h_d7`, cyclical encodings, `is_weekend`, `holiday_share` | Proxy needs same-weekday demand; seasonality and regional holidays | E2, B2 |
| Imbalance | "Extra weight" | `scale_pos_weight` in MS3; no upsampling | Upsampling would create training-serving skew | E2 |
| Serving | Hourly chart | Unchanged for now | Later milestone | E3 |
| Fallback source | Energy-Charts if SMARD is down | Not built | A failed source gives NaN plus a flag, and the next run repairs it | |
| Training window | Train 2024 | Starts 2024-02-17 06:00 UTC; weekly retraining uses a rolling window, and the test year is used once | Earlier weather forecasts are missing, and a fixed window would repeat the same model | |
| Orchestration | GitHub Actions cron | Kept for MS2; MS3 needs better control of the start time | Cron started 4–9 h late, and the forecast must be out before 12:00 | B1 |
| Inference start | GitHub Actions cron | Google Cloud Scheduler at 11:10 Berlin calls `workflow_dispatch`; runs before 10:00 are refused, runs after 12:00 are marked late | Only 5 % of scheduled runs started between 10:00 and 12:00 Berlin (decision #47); times in decision #63 | MS2 E1 |
| Stored features | Daily upsert | A row is frozen at 12:00 Berlin on D-1 and stores `fetched_at` | Training must see the row the forecast used (decision #45) | MS2 A1 |
| Success criteria | PR-AUC ≥ 0.75, F1 ≥ best baseline + 0.10 | Still the goal and reported every run; models are promoted for now at PR-AUC ≥ 0.60 and F1 ≥ best baseline + 0.05 | The first model reached 0.62 and + 0.097 on the test year; without a lower gate nothing is served (decision #58) | |

Details and smaller decisions are in `docs/ms2_decisions.md` and
`docs/ms3_decisions.md`.
