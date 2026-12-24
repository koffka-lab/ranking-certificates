# Experiment source guide

The [experiments directory](experiments/) contains 192 Python source files and nine text PTX kernels. Some files are executable programs. Others implement a policy, a loader, a verification routine or a CUDA operation used by a driver. The same file may occur in several directories because each study preserved its own implementation.

## What runs without biometric data

With Python 3.12 and the packages in [requirements.txt](requirements.txt), run the eleven commands in the [README](README.md). The first six exercise the synthetic and aggregate checks. The seventh verifies the experiment inventory, normalizes Windows line endings for checksums, compiles each script, checks the PTX fragments and tests directory configuration using temporary folders. The eighth and ninth commands test the current solver and new ECG results. The tenth checks Count tie sensitivity. The eleventh checks [grouping and error accounting](GROUPING.md). Compilation alone cannot validate an empirical result.

The repository contains no recordings, biometric templates, subject-level scores, record keys, review transcripts or verification archive. Never put them in a checkout. Use a fresh, access-controlled workspace for evidence, scratch space and measurement output. All reviewers in these experiments were simulated.

## Replaying approved evidence

The optional evidence procedure requires a separately authorized journal verification ZIP and its SHA-256 checksum. It does not retrieve data. Use the dependencies in [requirements-replay.txt](requirements-replay.txt). The reference platform is Windows with Python 3.12.14. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1. Keep assertions enabled.

Run [prepare_replay.py](prepare_replay.py) with the archive path, a new directory **outside** the checkout and the checksum supplied separately by the custodian. For example, in PowerShell with these three variables already defined, run

```powershell
python -I -B prepare_replay.py $archive $destination --sha256 $expectedChecksum
Set-Location -LiteralPath $destination
```

The builder checks the original ZIP and every manifest entry. It verifies the public sources against [EXPERIMENTS.sha256](EXPERIMENTS.sha256) before it creates any output. The new extraction substitutes the portable code, updates code digest references in the working copy and records the old and new digests in ReplayChanges.json. The original ZIP is never written to. The revised working digests document which files ran. Only the original archive can establish the earlier record. None of the measurement arrays, expected outputs or simulated response histories is regenerated during this preparation step.

From the newly created directory run

```console
python -I -B verify.py
python -I -B rerun.py
python -I -B comparison/Replay.py
python -I -B controls/Verify.py
python -I -B decision/Gait.py
python -I -B decision/Swaps.py
python -I -B study/replay.py
python -I -B shield/replay.py
python -I -B overlap/replay.py
python -I -B pair/replay.py
python -I -B blind/replay.py
python -I -B focus/replay.py
python -I -B switch/replay.py
python -I -B holdout/replay.py
```

These entry points check frozen measurements and decision histories. Some programs have additional `--full` modes that regenerate histories. The switches can substantially change runtime and memory use. The separate source-level checks below read original releases. Neither access to a ZIP nor an enabled flag supplies those releases.

## Program map

| Question | Implementations |
|---|---|
| How were eligibility and allocation checked? | [Source gates](experiments/gates/) and [ECG scoring](experiments/methods/) |
| What happens to rankings after follow-up? | [Gait rosters](experiments/large/), [gait and gaze stress tests](experiments/small/) and [main reconstruction](experiments/rerun.py) |
| What changes under a different reviewer schedule? | [Count and sensitivity](experiments/comparison/), [controls](experiments/controls/) and [decision targets](experiments/decision/) |
| Which rankings can change? | [Boundary tests](experiments/radius/), [allowance check](experiments/ThresholdReplay.py) and [paired uncertainty](experiments/units.py) |
| Which links must be authenticated? | [Anchor calculations](experiments/anchor/), [replication](experiments/replica/) and [independent finite checks](experiments/checks/) |
| Do results transfer? | [Heartprint validation](experiments/study/) |
| What if record errors are coherent? | [One source](experiments/shield/), [two sources](experiments/overlap/) and [whole records](experiments/pair/) |
| What if the intake record is compromised? | [Intake](experiments/blind/) and [concentrated errors](experiments/focus/) |
| Do swaps differ from replacements? | [Development](experiments/switch/) and [held-out evaluation](experiments/holdout/) |

## Source-level configuration

Only configure the variables needed for the selected study. Supply absolute directories through the process environment. Use working copies of original releases. Source programs may extract files and write derived data. Keep the resulting files under the same access controls as the underlying data. The default replay requires none of these source paths.

| Setting | Used for |
|---|---|
| GAIT_SOURCE | GaitRec metadata and signal files |
| EYE_SOURCE | GazeBase and GazeBaseVR archives and release metadata |
| ANCHOR_SOURCE | CODE-15% metadata, examination index and initial signal archives |
| NEW_SHARD | Additional CODE-15% release shard |
| HEARTPRINT_SOURCE | Working copy of Heartprint, including release metadata, spreadsheet, archive and extracted signals |
| UNRAR | Optional absolute path to the archive reader. The default executable is unrar on PATH. |
| STUDY_SCRATCH | Existing access-controlled directory for intermediate source selections |
| STUDY_HOME | Optional evidence root for independent examples run from a different location |
| LEGACY_GALLERY, LEGACY_TRANSFER, LEGACY_CAMERA, STREAM_KEYS | Historical standalone input modes. The current paper uses the imported scoring and stream functions. The earlier standalone inputs are outside this release. |

The CUDA programs load the NVIDIA driver on Windows and the adjacent PTX fragments. The reference device is a GeForce GTX 1650. Use a separate fresh reconstruction for a source run. For example, `python -I -B study/replay.py --source` checks the Heartprint selections and ordered lists against the frozen evidence. The production scoring scripts under small, large and radius use their own directories as working directories. Use `measure.py` for scoring. Do not run acquisition programs in the only copy of a replay tree. An absent data release cannot be replaced by a synthetic test.

## Compatibility notes

Paths specific to the development machine have been removed. Relative paths between sibling modules and working files are part of the experiment layout. The older [1Before.py](experiments/study/1Before.py) has the same eight-view board arguments as [audit.py](experiments/study/audit.py). The two programs produced byte-identical case, budget and path outputs in the validation run.

The editorial evidence omits two TeX fragments containing aggregate results. When these files are absent, [rerun.py](experiments/rerun.py) checks the regenerated bytes against the SHA-256 digests of the original tables after normalizing line endings. All other comparisons retain the original rules.

## Additional ECG validation

See [ECG.md](ECG.md) for the independent replay procedure, outside the original evidence archive.
