"""Verify curated evidence offline; does not execute models or call APIs."""
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def appended(before, after):
    result = {}
    assert before["version"] == after["version"]
    assert before["tasks"].keys() == after["tasks"].keys()
    for task, old in before["tasks"].items():
        new = after["tasks"][task]
        assert new["entries"][:len(old["entries"])] == old["entries"], task
        assert new["budget_rmb"] == old["budget_rmb"], task
        ids = [entry["call_id"] for entry in new["entries"]]
        assert len(ids) == len(set(ids)), task
        result[task] = new["entries"][len(old["entries"]):]
    return result


def main():
    manifest = read("manifest.json")
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, name
    original = read("ledger-before-b-import.json")
    baseline = read("ledger-before-live.json")
    coupon = read("ledger-after-coupon.json")
    final = read("ledger-after-gpu.json")
    imported = appended(original, baseline)
    provenance = read("b-import-provenance.json")
    assert len(provenance) == 45
    for task, count in [("coupon", 21), ("headlines", 24)]:
        assert len(imported[task]) == count
        assert {e["call_id"] for e in imported[task]} == {
            e["call_id"] for e in provenance if e["canonical_task_id"] == task
        }
    appended(baseline, coupon)
    appended(coupon, final)
    additions = appended(baseline, final)
    new_calls = [e for entries in additions.values() for e in entries]
    verification = read("verification.json")
    assert len(new_calls) == verification["new_llm_calls"] == 13
    assert len(additions["coupon"]) == 10
    assert len(additions["headlines"]) == 3
    for entry in new_calls:
        assert entry["status"] == "settled"
        assert entry["model"] == "DeepSeek-V4.1-Flash"
        expected = (Decimal(entry["input_tokens"]) + Decimal(4) * entry["output_tokens"]) / 1_000_000
        assert Decimal(entry["cost_rmb"]) == expected
        assert Decimal(entry["reserved_rmb"]) == 0
    total = sum((Decimal(e["cost_rmb"]) for e in new_calls), Decimal(0))
    assert total == Decimal(verification["new_course_cost_rmb"])
    for task, values in verification["tasks"].items():
        assert digest(ROOT / task / "predictions.csv") == values["predictions_sha256"]
    print(f"Verified {len(manifest)} evidence files; 45 imported calls; 13 new calls / RMB {total}.")


if __name__ == "__main__":
    main()
