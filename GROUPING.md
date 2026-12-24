# Grouping, conditional guarantees and audit costs

These are retrospective checks of the frozen gait and ECG cases. Every reviewer is simulated. Counts are aggregate decisions, not numbers of independent people. The same cases appear under multiple assumptions.

## Two different comparisons

1. In [group_results.csv](group_results.csv), keep every acquired answer fixed. Filter the feasible assignments using only the stated grouping information. Count correct whole panel vectors, disagreements requiring further review (open), incorrect decisions and empty feasible sets (inconsistent). Both open and inconsistent withhold the certificate. Only an open case can be resolved by narrowing its existing list.
2. In [group_costs.csv](group_costs.csv), compare full acquisition with the exhausted first row and column alone. Trusted groups on each side allow the same local match to be recognized across panels. At most q minus one of the 2q minus one panels can be affected within the cap. A strict majority recovers the full matching. This control uses extra side information. Its question count excludes obtaining or authenticating that information.

The groups are anonymous recording labels, permuted separately for each visit. The scorer compares labels only within a visit. A cross-visit identity key generates replies and scores decisions in the simulation. It is withheld from the decision rules.

## Fields and assumptions

- Arms ordinary and targeted refer to gait. The bounded ECG arm includes 15 clean and 480 redirected cases. The constructed ECG arm uses five possible placements. Arms m5 to m9 refer to complete boards beyond the working allowance. A blank cross_exact means the majority guarantee was not evaluated there.
- Rules none, left, right and both describe trusted within-visit groups. For known_omission, remove one specified view and sum over all 2q possible omissions. For unknown, take the union of feasible assignments over all possible omissions before deciding. Hence these rows have different denominators.
- In altered_both, the first left view's group labels for the original and spare slots are swapped and then trusted. In altered_unknown, the decision allows one unknown view to be unreliable. Only positive redirection levels are eligible. The bounded altered rows therefore have 480 cases.
- The fields initial and cross count distinct acquired answers. The field errors counts disagreements at initial acquisition. The field board counts all possible entries. The fields inspections and passed describe a separate simulated custodian check on the fixed initial transcript. The checker privately compares distinct entries in panel, row and column order against the reference, stopping when the accumulated errors exceed the allowance or when accumulated errors plus uninspected answers cannot exceed it. Only the pass bit would be disclosed. This model requires independent correctness and counts comparisons, not human time. It does not establish a bound for later answers.
- [ecg_paid.csv](ecg_paid.csv) splits the five-redirection cases by acquired errors. Sum rows through eight and from nine upward to recover the two strata of the initial-decision table. Do not add these rows to the parent arm.

## Ungrouped comparison on the same 480 cases

For one to four ECG redirections, allowing one unreliable view and ignoring grouping produced the same totals. Both yielded 183 correct panel decisions, 297 open cases and zero false certificates. The safeguard avoided the errors caused by trusting corrupted groups. It certified no additional rankings over the ungrouped baseline in this comparison.

To match denominators, compare the bounded `altered_unknown` row in [group_results.csv](group_results.csv) with the sum of rows 1 through 4 in [ecg_boundary.csv](ecg_boundary.csv). The bounded `none` row also includes 15 clean controls, all correct, which explains its total of 198 correct decisions.

## Checks

Run `python test_grouping.py` for synthetic controls, boundary tests and reconciliation across the published tables. Arithmetic alone cannot verify the measurements. With authorized offline evidence, run the following command from the source directory with three arguments.

```console
python -I -B grouping_replay.py ECG_SCORES LARGE NEW_DIRECTORY
```

ECG_SCORES contains the 15 frozen roster files. LARGE contains the extracted gait input and proof directories. Supply a fresh destination outside the source tree. Compare the three generated CSVs with the files here. Keep the controlled inputs outside the public repository.

## Reconstruction API

An empty dictionary from `acquisition.crosses` means no assignment fits the partial-roster model. Withhold the certificate. Treat keys as opaque. Use `decode_slots` or `maps` to read them. The root implementation supports slot indices above 255 while retaining historical one-byte keys for small assignments. The archived experiments preserve their original formats.
