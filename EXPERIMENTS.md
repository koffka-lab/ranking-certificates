# Experiment guide

The root experiments run offline. The [source guide](REPLAY.md) connects them to the full [experiment implementations](experiments/) and documents which analyses require additional evidence. The root scripts reproduce the finite tests, the nine-view separation, the small-board checks, the six-view authentication example and the cost calculations for grouped empirical profiles. The [data dictionary](DATA.md) defines profile weights, capacities, targets and frequencies.

## Current submission

The core tests cover exact resolution costs, gait, gaze and allowance sensitivity. See the [additional ECG study](ECG.md) for the frozen tie rule and correlated errors. The earlier authentication, register and source-protection studies remain available as exploratory material. They use different assumptions and do not support the core theorem.

## Scope of the comparison

Question counts are from simulated reviewers. Columns A and B give optimal worst-case additional question counts for adaptive and batch review. An actual answer path can use fewer questions. The same people can contribute to several tables. These counts are descriptive. Neither their rows nor sums over them represent independent participants.

The aggregate checks below use grouped results as their inputs. They do not regenerate raw recordings, scores, membership choices, individual answer paths or source eligibility. Those computations require separate controlled evidence. The mathematical tests have no such dependency.

| Experiment | Results |
|---|---|
| Gait orders and score controls | [Gait](gait.csv), [controls](controls.csv), [hits by direction](aggregates/large/Hits.csv) |
| Gaze and gait stress tests | [Grouped costs](profiles.csv), [hit counts](aggregates/small/Hits.csv), [query and vote totals](aggregates/small/Trials.csv) |
| Ranking changes and ties | [Boundary](aggregates/radius/Boundary.csv), [ties](aggregates/radius/Ties.csv), [trusted links](aggregates/radius/Trusted.csv), [hits](aggregates/radius/Hits.csv) |
| Authentication and greedy selection | [Anchor comparison](aggregates/anchor/Greedy.csv), [replication](aggregates/replica/Breakdown.csv) |
| ECG transfer | [Costs by design](aggregates/study/Cases.csv) |
| Coherent substitutions and shared errors | [Single source](aggregates/shield/Cases.csv), [two sources](aggregates/overlap/Results.csv), [whole records](aggregates/pair/Table.csv) |
| Compromised intake and concentrated errors | [Intake](aggregates/blind/Summary.csv), [error placement](aggregates/focus/Summary.csv) |
| Replacements and swaps | [Development](aggregates/switch/Summary.csv), [holdout](aggregates/holdout/Summary.csv), [paired outcomes](swaps.csv) |

See [grouping rules](aggregates/GROUPS.md) for the aggregation keys. The two schedule tables pool over rosters within each arm and operation. Replacement combines left and right. Altered combines replacement and swap. Choose one level of that hierarchy when computing a total. The paired table describes a particular evaluation and must not be added to these pooled counts. Blank costs denote undefined quantities. Do not replace them with zero.

## Checks

Run `python check_tables.py` to verify file hashes and compute the reported differences. The grouped schedules are checked against their own operation totals. The script separates worst-case depth from path usage and separates disagreements from strict reversals. For the exhaustive ranking experiments, run `python finite.py`, `python example.py` and `python replay.py`. The other synthetic checks are `python boards.py` and `python boundary.py`.
