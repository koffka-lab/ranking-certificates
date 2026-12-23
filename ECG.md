# New nine-view validation

The [locked design](ECG-protocol.md) specifies selection and experimental arms. The earlier studies used other CODE-15% files. This sample uses only returners with both recorded exams in file 16 and no other exams in the release, plus file-16 singletons. It is independent by study code within the same data source. Study codes are the source reference. Identity has no external civil verification.

## Public replay

Run `python check_ecg.py` with the repository dependencies. It uses the earlier [development bins](profiles.csv) and [new ECG bins](ecg_profiles.csv). Each row contains only weights, remaining capacities, positive counts, local output classes and a frequency. Local class numbers reveal no winning method. Rows omit unanimous decisions, whose follow-up costs are zero. The empirical frequencies, observed paths summarized in tables and robustness counts are inputs to the public check.

* [Audit totals](ecg_audits.csv) distinguish the bounded redirection series, including a shared clean case once per roster, and a separate challenge. Targets are joint panel rankings, pooled rankings and projections onto individual directions. Never sum targets or count projections as different people. The direction rows repeat the initial cost for each of 18 separate projected decisions.
* In the audit table, n counts decisions. Initial counts all acquired distinct answers. Multiple counts ambiguous assignment lists. Disputed counts lists with multiple output labels. A, indexed, weighted and B sum worst-case follow-up depths for the optimum, indexed Count, weight-tied Count and minimum batch. The two loss columns count depths above the optimum. The four actual columns give simulated usage for the same methods. Exact less and exact more compare the optimal adaptive policy against weight-tied Count only among disputes. The other disputes used equal numbers of questions.
* [Error sensitivity](ecg_boundary.csv) counts correct, undecided and false decisions after acquisition, before follow-up. Each redirection changes two potential answers. Paid errors count only entries actually purchased. Up to four redirections are inside the cap. Higher levels test the consequences of a wrong working assumption. These designed perturbations do not measure prevalence.

## Optional source reconstruction

Obtain [Ribeiro et al., CODE-15%](https://doi.org/10.5281/zenodo.4916206) from the publisher under its source terms. Place exams.csv, exams_part16.zip and the record metadata JSON from the Zenodo record API saved as code.json in a controlled directory. Set ANCHOR_SOURCE to that absolute directory. The reference environment is described in [REPLAY.md](REPLAY.md). Use a Windows NVIDIA driver with support for the included PTX. The derived files in both output directories are controlled. Use two new directories outside the repository.

```powershell
python -I -B score_ecg.py $privateScores
python -I -B audit_ecg.py $privateScores $privateAudit
```

The scorer checks publisher checksums and each CPU and CUDA rank list. The audit shares potential answers across policies. Compare the three aggregate ECG CSV files in the new directory with the repository. The local per-roster breakdown stays outside the public release. No training occurs. Dates and precise visit gaps are unavailable. All reviewers are simulated.

## Additional sensitivity check

Run `python count_limits.py` to check the best and worst possible Count tie choices after the frozen comparison. No Count tie policy attained the optimum in nine individual projections and one pooled decision. All are from the constructed stress arm. In all cases the fixed batch also attained the optimum. The primary panel decision showed no worst-case depth difference. The counts for distinct targets must stay separate.
