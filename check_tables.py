"""Check published aggregates. No access to individual observations."""
from pathlib import Path
from csv import DictReader
import hashlib

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(DictReader(f))


def total(records, field):
    return sum(int(r[field]) for r in records)


def schedules(folder, fields):
    data = rows(f"aggregates/{folder}/Summary.csv")
    for arm in sorted({x["arm"] for x in data}):
        d = {x["case"]: x for x in data if x["arm"] == arm}
        for field in fields:
            value = {k: int(v[field]) for k, v in d.items()}
            assert value["replacement"] == value["left"] + value["right"]
            assert value["altered"] == value["swap"] + value["replacement"]
        for case in ("swap", "replacement"):
            n, base, method = (int(d[case][f]) for f in fields[:3])
            assert 0 <= base <= n and 0 <= method <= n
            print(folder, arm, case, fields[2], "minus", fields[1], method - base, "of", n)


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, name
    gait = [r for r in rows("gait.csv") if r["target"] == "panel"]
    assert total(gait, "audits") == 887
    assert total(gait, "optimal_depth") == total(gait, "count_depth") == 1904
    print("Gait, realized Count minus optimal", total(gait, "count_used") - total(gait, "optimal_used"))
    print("Reopened and strict", total(gait, "lost_at_eight"), total(gait, "strict_reversal"))
    stress = rows("aggregates/small/Trials.csv")
    assert total(stress, "Rows") == 784
    print("Stress, batch minus adaptive guaranteed cost", total(stress, "B") - total(stress, "A"))
    replication = rows("aggregates/replica/Breakdown.csv")
    for r in replication:
        assert int(r["wins"]) + int(r["ties"]) + int(r["losses"]) == int(r["N"])
        assert int(r["primary"]) - int(r["exact"]) == int(r["saved"])
    r = next(x for x in replication if x["group"] == "All")
    print("Authentication, saved and number of tasks", r["saved"], r["N"])
    schedules("switch", ["settings", "splitChase", "safe", "survey", "burst"])
    schedules("holdout", ["trials", "base", "refined"])
    print("Aggregate checks passed")


if __name__ == "__main__":
    main()
