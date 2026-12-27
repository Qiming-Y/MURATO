"""Recompute MURATO measurements from a local checkout. No network or training.

Use Python 3.11+ with NumPy. Select one study with --study, or run all six.
Use --details for the full textual report of the archived checks.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import check_studies as studies


HERE = Path(__file__).resolve().parent
# Archive digest, number of members, total uncompressed bytes.
PANELS = {
    "results": ("6b061556566d9aa02ecd60ea65894d8a5b31fb221f647c6e68cb153afe379f4c", 2102, 40214445),
    "components": ("d817a9c087c97920f5003141966486a2d51ef3a2d49bf9f6bdf3614baf5c0001", 2, 3118224),
    "controls": ("39c5e922ad2739c61279f9d19100aba844ece99b7c3d62681a236d9ee8f6cb04", 171, 4943789),
}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_source():
    records = json.loads((HERE / "provenance.json").read_bytes())
    studies.require(len(records) == 55, "Missing source records")
    for name, item in records.items():
        file = (HERE / name).resolve()
        studies.require(file.parent in (HERE / "simulation", HERE / "ablation"), "Invalid module path")
        # Windows Git checkouts may use CRLF instead of LF for text.
        data = file.read_bytes().replace(b"\r\n", b"\n")
        studies.require(hashlib.sha256(data).hexdigest() == item["published_sha256"], name)
    print("PASS 55 source, test and configuration files", flush=True)


def check_panel(name, folder, details):
    def execute(*args):
        command = [sys.executable, "-B", "-X", "utf8", *args]
        p = subprocess.run(command, cwd=folder, capture_output=True, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"{name}: {p.stdout}\n{p.stderr}")
        if details:
            print(p.stdout)
        return p.stdout

    if name == "results":
        execute("check_tables.py")
        execute("check_stability.py")
        effects = table(folder / "experiments/forward/summary/paired_effects.csv")
        rows = [r for r in effects if r["metric"] == "completion_pct"
                and r["effect"] == "training_test_off"]
        print("PASS 8,000 validation records, 10,550 evaluations and 100 training curves.")
        for r in rows:
            print(f"  Forwarding enabled vs disabled in training, local execution, "
                  f"noise {r['noise']}: {float(r['mean']):+.3f} pp.")
    elif name == "components":
        report = execute("check_panels.py")
        print("PASS 6,250 physical, 1,500 ablation and 500 shared reference records.")
        for row in report.splitlines():
            if "fixed_targets minus full" in row:
                print(" ", row)
    else:
        execute("analyze.py", "reference")
        print("PASS 100 rule evaluations, 30,000 actions and 550 reference evaluations.")
        for r in table(folder / "summary.csv"):
            if r["metric"] == "global_completion_rate":
                print(f"  {r['method']} completion: {100 * float(r['mean']):.2f}%")


def run(name, details):
    if name in studies.ARCHIVES:
        result = studies.run(name)
        print("PASS", studies.summary(name, result))
        if name == "factorial":
            contrast = result["metrics"]["completion_pct"]["contrasts"]
            for key in ("reward_proxy", "action_perturbation", "interaction"):
                r = contrast[key]
                print(f"  {key}: {r['mean']:+.4f} pp, {r['positive']}/5 positive.")
        if details:
            print(json.dumps(result, indent=2, allow_nan=False))
        return
    digest, count, size = PANELS[name]
    path = HERE / "data" / (name + ".zip")
    blob = path.read_bytes()
    studies.require(hashlib.sha256(blob).hexdigest() == digest, "Digest mismatch: " + name)
    with tempfile.TemporaryDirectory(prefix="murato_") as t:
        import io
        root = Path(t).resolve()
        files = set()
        total = 0
        for key, length, src in studies.entries(io.BytesIO(blob), False):
            target = (root / key).resolve()
            studies.require(target.is_relative_to(root / name) and target not in files, key)
            files.add(target)
            total += length
            studies.require(total <= size and len(files) <= count, "Invalid archive size")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(src.read())
        studies.require(total == size and len(files) == count, "Archive incomplete")
        check_panel(name, root / name, details)


if __name__ == "__main__":
    choices = [*PANELS, "factorial", "bandwidth", "radio"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=choices)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    check_source()
    for study in ([args.study] if args.study else choices):
        print(f"\nChecking {study}", flush=True)
        run(study, args.details)
    print("\nPASS All requested checks completed.")
