"""Offline replay of additional analyses. Requires Python 3.12 and NumPy."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "additional_analysis" / "DKE_Analysis.zip"
EXPECTED = "b7158cae751f81a769f9fb95e91423abaaf522275fe4f971777388114ca4d251"


def extract(src, dest, count):
    with ZipFile(src) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == count
        assert all((dest / name).resolve().is_relative_to(dest) for name in names)
        archive.extractall(dest)


def run(folder, name, *args):
    subprocess.run([sys.executable, "-B", name, *args], cwd=folder, check=True)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_s14(reference, out):
    # Decisions and counts must agree exactly. Only continuous statistics get a tolerance.
    files = sorted(f.name for f in reference.glob("*.csv"))
    assert len(files) == 8 and files == sorted(f.name for f in out.glob("*.csv"))
    continuous = {"pp", "lo", "hi", "adjlo", "adjhi", "max_diff_half"}
    for name in files:
        original, rebuilt = rows(reference / name), rows(out / name)
        assert original and len(original) == len(rebuilt), name
        for i, (a, b) in enumerate(zip(original, rebuilt, strict=True), 1):
            assert a.keys() == b.keys(), name
            for k in a:
                if k in continuous:
                    assert abs(float(a[k]) - float(b[k])) < 1e-8, (name, i, k)
                else:
                    assert a[k] == b[k], (name, i, k)
    print("PASS S14: eight CSV files, including routes and contrasts.", flush=True)


def check_pilot(folder):
    cases = rows(folder / "test_choices.csv")
    summaries = rows(folder / "policies.csv")
    assert len(cases) == 2 * 192 * 2
    assert {r["model"] for r in summaries} == {"g9", "q14"}
    assert len(summaries) == len({(r["model"], r["policy"]) for r in summaries}) == 20
    for result in summaries:
        model, policy = result["model"], result["policy"]
        weights = defaultdict(float)
        errors = fixes = spoils = initial = 0
        for row in cases:
            if row["model"] != model:
                continue
            p = float(row[policy])
            assert p in {0, 0.5, 1}
            weights[row["table"]] += p
            a, b = int(row["initial_ok"]), int(row["review_ok"])
            initial += a
            errors += p * (1 - a)
            fixes += p * (b > a)
            spoils += p * (a > b)
        assert len(weights) == 192 and set(weights.values()) == {int(policy != "none")}
        actual = [sum(weights.values()), errors, fixes, spoils, initial + fixes - spoils]
        expected = [float(result[k]) for k in ("selected", "errors", "fix", "spoil", "final")]
        assert actual == expected, (model, policy, actual, expected)
    print("PASS S15 pilot: 20 policy summaries from 768 scored rows.", flush=True)


def main():
    if not __debug__:
        raise SystemExit("Do not disable Python assertions.")
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == EXPECTED
    with TemporaryDirectory(prefix="review-check-") as tmp:
        work = Path(tmp).resolve()
        outer, inner = work / "tables", work / "controlled"
        extract(ARCHIVE, outer, 29)
        extract(outer / "controlled_analysis.zip", inner, 33)
        # Run the score-only checks in a scratch tree; the table builder writes files.
        check_pilot(outer / "paper/research/dke_wtq_v1")
        inputs = outer / "paper/DKE_v1/evidence_inputs.json"
        original = json.loads(inputs.read_bytes())
        run(outer, "tools/build_dke_v1_tables.py")
        assert len(original) == 19 and json.loads(inputs.read_bytes()) == original
        assert {p.stem for p in (inputs.parent / "tables").glob("*.tex")} == {
            "natural_wtq", "natural_evidence", "natural_actions", "natural_sql_detail"
        }
        print("PASS S15-S16: 19 input hashes and four table fragments.", flush=True)
        run(inner, "matching.py")
        run(inner, "revision.py", ROOT, work / "s13")
        run(inner, "compare.py", work / "s13")
        run(inner, "v3.py", ROOT, work / "s14")
        check_s14(inner / "v3_results", work / "s14")
    print("PASS: S13-S16. No generation or optional model-dependent checks were run.")


if __name__ == "__main__":
    main()
