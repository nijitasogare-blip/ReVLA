# Recalculating the reported statistics

Run `python -m paper.report` from the repository root. This reads numeric extracts and returns JSON. It does not regenerate camera frames, feature tensors, or closed-loop trajectories.

| Extract | Unit | What is computed |
|---|---|---|
| `recovery.csv` | 80 task × condition counts, 10 trials per branch per row | Task success, differences in percentage points, wins/losses/ties and overlap bounds |
| `features.csv` | 433 source-I observations and 114 held-out source-II observations | Relative feature displacement at observed and matched write counts |
| `calibration.csv` | 1,040 queries in 50 clean Object episodes | Per-gate weighted empirical p95, tie mass and inclusive write rate |
| `development.csv` | 30 initial states × five clean conditions | Retention, losses and gains against A |

**Historical comparison.** For counts X and R out of n, the number of X-only successes lies between `max(0, X-R)` and `min(X, n-R)`. Sum these bounds across tasks. The observed `pixel_only` column uses nominal trial matching, not verified equality of reset states.

**Fixed observations.** Fit thresholds on source I tasks 0–7 with one sequence per task. Evaluate tasks 8 and 9 separately in each source. Sort each gate's scores within task and keep the smaller of the two write counts. Divide the sum of selected relative norms by **all** observations in that task, then average the two tasks equally. The T minus P gap changes from 0.329 to 0.013 pp in I and 0.851 to 0.046 pp in II. The two sources differ in how states were reached. This retrospective ranking uses future scores and is not an online controller.

**Clean calibration.** Each task has equal mass, episodes have equal mass within a task, and queries have equal mass within an episode. The first observed score with cumulative mass at least 0.95 defines the threshold. Ties count as writes. The resulting thresholds (T: 0.0613441, P: 0.0346324) belong to this clean rollout study only, not the historical comparison or feature ranking study.

**Clean development.** A and B are separate unmodified runs. W always writes, T is token-gated and P is pooled. Among the 25 states solved by A, B retains 25, W retains 24, T and P each retain 23. Gains on the other five states do not cancel losses in the retention metric. This single development run does not show a retention advantage from gating and is not a held-out test result.
