# Data dictionary and interpretation

## Decision profiles

Each row of [profiles.csv](profiles.csv) is one frequency bin among disputed decisions. A space separates candidate slots in reconstruction order. A slash separates four integers within a slot.

1. Remaining weight, equal to one plus the remaining error allowance.
2. Remaining capacity, the number of distinct unasked entries for this slot.
3. Number of accepted positive entries for this slot at acquisition.
4. Local output label. Two labels match exactly when the two candidates yield the same target.

Label numbers start over in each profile. They do not encode biometric identities, methods, nominations or the winning system. A frequency is a count of occurrences of the mathematical state. States with just one output need zero additional questions and are omitted.

| Target | Disputes | Minimum worst-case depth, summed | Indexed Count | Adverse ties |
|---|---:|---:|---:|---:|
| gait_panel | 349 | 1,904 | 1,904 | 1,904 |
| gait_pooled | 7 | 41 | 41 | 41 |
| walk8 | 18 | 78 | 78 | 78 |
| eye8 | 157 | 1,001 | 1,001 | 1,001 |
| eye22 | 329 | 6,597 | 6,597 | 6,632 |
| eye22_single | 2,405 | 37,986 | 38,048 | 38,324 |

The first two rows describe different decisions on the same gait audits. The three smaller complete-output tests reuse participants. The last row projects individual directed orders from controlled histories. The rows are dependent. Never add them as if they counted distinct people. Optimizing over tied choices by searching future answers recovered the optimum in every empirical profile. The synthetic family tests other mathematical configurations.

## Aggregate data

* [gait.csv](gait.csv) gives initial and additional questions by design and target. The initial cost is shared across targets. Depth is a guarantee summed over separate decision problems. Used counts refer to simulated paths. The two Count variants break score ties by candidate order and by physical entry coordinate. The last two fields count lost certificates and the subset allowing strict reversal at eight errors on each target's own final transcript. The change in allowance did not alter the paid answers.
* [controls.csv](controls.csv) counts decisions among ambiguous assignments. Gap uses common links only. Move permits any single move. Relax allows separate choices by panel. Exact uses one feasible assignment across all panels.
* [swaps.csv](swaps.csv) gives a paired contingency table for each target. A setting counts once in each target. The swap study uses repeated settings of a single roster. A decision by only one schedule means the other abstained. The pooled and winner targets are retrospective.

## Access to underlying releases

The main analyses used [GaitRec](https://doi.org/10.6084/m9.figshare.c.4788012) and [GazeBase](https://doi.org/10.6084/m9.figshare.12912257.v3). The separate register illustration used [Heartprint](https://doi.org/10.6084/m9.figshare.20105354.v3). Consult each source for its own license and access conditions. This repository contains no recordings or individual features. Estimates of actual reviewer error rates or human time cannot be obtained from simulations.

## Nine-view validation

[ECG.md](ECG.md) defines the held-out aggregates and explains how to reproduce the decision costs. The ECG response schedules and people are separate from the earlier development profiles.
