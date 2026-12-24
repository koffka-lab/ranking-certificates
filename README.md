# Ranking certificates

This repository checks how many additional questions a reviewer needs to establish a fixed ranking when earlier pairwise answers can be wrong. Repeating the same question returns the same answer. The audit must retain every assignment consistent with the allowed number of wrong answers, including those that imply a tie.

## What is available

The original eight core Python modules implement acquisition, the policies, search, synthetic experiments and grouped replay. [Experiment guide](EXPERIMENTS.md) maps the additional results to the article and supplement. [Aggregate checks](check_tables.py) validate the grouped comparisons across the studies. The [source guide](REPLAY.md) explains how the [192 experiment scripts and nine CUDA kernels](experiments/) fit together. Replaying the empirical studies requires separate controlled inputs. Participant data and verification archives stay outside this repository.

## Run the checks

Use Python 3.12 with assertions enabled. The core budget checks need only the standard library. The end-to-end example, small-board tests and coverage calculations additionally use NumPy. The tested version is pinned in `requirements.txt`. Once these dependencies are present, all checks run offline from the project root.

```console
python finite.py
python replay.py
python example.py
python boards.py
python boundary.py
python check_tables.py
python check_sources.py
python test_solver.py
python check_ecg.py
python count_limits.py
python test_grouping.py
```

The first two checks enumerate synthetic histories and recalculate worst-case depths for abstract decision problems. The next three use synthetic examples only. The sixth script verifies file checksums and compares the aggregate tables. The seventh command checks source integrity, compiles Python code and tests directory configuration. The eighth and ninth commands check the single-pivot solver and recompute adaptive depths and batch costs for the ECG validation. The tenth command checks the best and worst Count tie choices on the new profiles. The eleventh tests grouping, abstention, large slot indices and consistency of the new aggregate tables. The five-view enumeration considers all 33,554,432 masks and needs more memory than the other tests.

## Reliability and follow-up cost

The exact bound applies after acquisition. A saving in worst-case depth does not establish a reduction in end-to-end review. [The ECG protocol](ECG-protocol.md) separates a new subject-disjoint test from the 256 development bins. [The new rule](tie_rule.py) was chosen after exploring tie policies on those earlier bins. [The analysis](ECG.md) reports outcomes including failures after violating the cap.

Use `policy.adaptive(s,u,y,g)` for the exact initial cost and plan. It selects the first largest positive count and groups indexed output labels in one pass. Time and auxiliary storage are linear in slots with constant-time label lookup. This excludes determining the output labels, extracting candidate assignments and evaluating the batch. The diagnostic `evaluate` still compares legacy formulas at every pivot. The independent recursive search can be expensive.

## When grouping is available

The [grouping controls](GROUPING.md) retain visit-local recording membership without disclosing cross-visit matches. They compare full, partial and corrupted grouping, report a separate cost for independently checking the allowance and supply the [five-redirection error breakdown](ecg_paid.csv). The [reconstruction API](GROUPING.md#reconstruction-api) documents abstention and wide slot indices.

## Guide to the files

| Question | Implementation and evidence |
|---|---|
| How do the initial greedy search and reconstruction work? | [acquisition.py](acquisition.py) and a complete [synthetic example](example.py) |
| What are the exact adaptive and fixed costs? | [policy.py](policy.py) implements the policies. [certificates.py](certificates.py) checks them by recursive search and integer allocation. |
| Can the simpler Count rule match the optimum? | [finite.py](finite.py) enumerates the family in Supplement Table I. [replay.py](replay.py) checks the empirical decision profiles in Supplement Table VII. |
| What changes when the error allowance increases? | [gait.csv](gait.csv) contains aggregate results by design and target for main Tables V and VI. |
| Which comparisons settle without another question? | [controls.csv](controls.csv) groups decisions for the four checks in main Table IV. |
| Can synthetic examples test the structure of the proofs? | [boards.py](boards.py) checks localization on small boards. [boundary.py](boundary.py) tests the separate authentication problem and the six-view obstruction. |
| How do the two registration schedules compare? | [swaps.csv](swaps.csv) gives paired decision counts for the separate exploratory register study. |

## Synthetic result

The finite audit spans 25,020 configurations with two through eleven views per visit. The adaptive and fixed formulas match their respective searches. The adaptive depth is strictly smaller in 4,277 configurations. The sufficient condition for Count covers 12,460. With adverse choices among tied questions, Count exceeds the optimum in 1,573 cases. Even the best choice among ties leaves 87 losses in this enumerated family.

The first such loss in this family occurs at nine views. The [worked example](example.py) constructs a complete synthetic board, collects replies, reconstructs five assignments and compares two search implementations. Both the optimal adaptive and fixed costs are seven questions. Every Count tie policy needs eight in the worst case. The last two comparisons extend the finite audit. They are mathematical checks with no interpretation as rates in a population.

## Data and scope

[Data dictionary](DATA.md) describes every input. The [profile histogram](profiles.csv) uses only integer game parameters, abstract output classes and frequencies. It contains no subject or audit keys. The reader can recompute the worst-case budgets without access to biometric recordings. The observed simulated trajectory lengths and sensitivity counts are supplied as aggregates. Rebuilding nominations or individual reviewer transcripts from those summaries is outside the scope of this package.

The eleven root checks require no identities, signals, trial metadata, linkage keys, individual predictions, reviewer records or network access. The algorithms assume a specified acquisition and explicit error limits. A successful calculation cannot establish that a deployment meets those limits.

## Author declaration

AI use: None.
