"""Verify the MURATO bandwidth, matched-update and radio measurements offline.

Run python -B check_studies.py to check all three archives under data/.
Use --study factorial, --study bandwidth or --study radio to select one.
Add --json to print the full verified estimates and per-seed results.
Requires Python 3.11+ with lzma support and NumPy 2.x (tested with 2.1.0).

Each study averages over test layouts within each model, then pairs five
training seeds. Intervals are descriptive and unadjusted. All percentage
differences are percentage points (pp). A and D have study-specific meanings.
No simulation, policy loading or retraining occurs. Archived run.py files
are checked as protocol inputs only. Model files are identified by digest.
"""
import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

# Filename, compressed file SHA-256, complete.json SHA-256, members, raw bytes.
ARCHIVES = {
    "bandwidth": (
        "bandwidth.zip",
        "e564a13a03f9832f892665bbf230cb82941b5c4c6f0dfa4b4d49ddc232d05398",
        "2afa41c3836b61a279f4accefe79332b7bf771eedfbb5b1f04cf182b9b82abd2",
        1207, 2129479,
    ),
    "factorial": (
        "factorial.zip",
        "1377b80a9bffee0a69377c2a9057b907280af8de82e3bcd8197b76b590f21879",
        "72e8ce0d39423446538e59e653379d28c88f7da312a0ff5a60d07491733ee411",
        25, 1091373,
    ),
    "radio": (
        "radio.tar.xz",
        "c7285cf684c0d5cb576283cb0d88360e867222ad7bcfffdc8f409aeb46d11377",
        "32132f113f6f95adc048abc1e9ff9b60aee6931ccd6d2572276a127eb495d04d",
        5004, 148929332,
    ),
}
FACT_LOCK = "5dfa21abdf7280d4a142432fc239d57744446f2db2219020606ebf808253c492"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def entries(blob, is_tar):
    if is_tar:
        with tarfile.open(fileobj=blob, mode="r:xz") as archive:
            for item in archive:
                require(item.isreg() and not item.issparse(), "Expected ordinary files")
                with archive.extractfile(item) as raw:
                    yield item.name, item.size, raw
    else:
        with zipfile.ZipFile(blob) as archive:
            for item in archive.infolist():
                require(stat.S_ISREG(item.external_attr >> 16), "Expected ordinary files")
                with archive.open(item) as raw:
                    yield item.filename, item.file_size, raw


def unpack(study, root):
    filename, expected, receipt, count, size = ARCHIVES[study]
    path = Path(__file__).resolve().parent / "data" / filename
    require(path.is_file() and not path.is_symlink(), "Missing regular archive " + filename)
    require(path.stat().st_size <= 22 * 1024**2, "Archive too large")
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == expected, "Archive digest mismatch for " + filename)
    seen = set()
    total = 0
    for name, length, src in entries(io.BytesIO(blob), filename.endswith(".tar.xz")):
        parts = name.split("/")
        require(parts[0] == study and 2 <= len(parts) <= 4, "Unexpected archive path")
        require(all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part) for part in parts),
                "Unsafe archive path")
        require(name.casefold() not in seen, "Duplicate file")
        seen.add(name.casefold())
        total += length
        require(0 < length <= 1024**2 and total <= size and len(seen) <= count, "Bad size")
        target = root.joinpath(*parts)
        require(target.resolve().is_relative_to(root), "Invalid destination")
        data = src.read(length + 1)
        require(len(data) == length, "Incomplete file")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as dest:
            dest.write(data)
    require(len(seen) == count and total == size, "Archive inventory mismatch")
    here = root / study
    manifest = (here / "records" / "complete.json").read_bytes()
    require(sha256(manifest).hexdigest() == receipt, "Measurement manifest mismatch")
    return here


def run(study):
    receipt = ARCHIVES[study][2]
    commands = {
        "bandwidth": ["standalone.py", "--all"],
        "factorial": ["analyze.py", "--expected-lock", FACT_LOCK],
        "radio": ["analyze.py", "--all", "--measurements", receipt],
    }
    with tempfile.TemporaryDirectory(prefix="study_") as tmp:
        root = Path(tmp).resolve() / "data" / "measurements"
        folder = unpack(study, root)
        cmd = [sys.executable, "-E", "-P", "-B", "-X", "utf8", *commands[study]]
        proc = subprocess.run(cmd, cwd=folder, capture_output=True, encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(f"{study} verification failed\n{proc.stderr}")
        report = json.loads(proc.stdout)
        if study != "bandwidth":
            require(report["complete_sha256"] == receipt, "Report manifest mismatch")
        return report


def close(value, reference):
    require(math.isclose(value, reference, abs_tol=1e-9, rel_tol=0), "Estimate mismatch")


def summary(study, report):
    if study == "bandwidth":
        table = report["results"]
        require(len(table) == 4, "Expected two fleets and two policies")
        counts = [sum(t["forwarded_units"][arm]["positive_missions"] for t in table.values())
                  for arm in ("fixed", "scaled", "local")]
        require(counts == [0, 381, 0], "Forwarding counts changed")
        effects = [t["completion_pct"]["scaled-local"]["mean"] for t in table.values()]
        close(min(effects), -0.15664599830158452)
        close(max(effects), 0.17538783912547656)
        return ("Bandwidth | 1,200 missions. Forwarding at fixed and scaled uplink: "
                f"{counts[0]}/400 and {counts[1]}/400.\n"
                f"  Completion with vs without forwarding at scaled uplink: "
                f"{min(effects):+.4f} to {max(effects):+.4f} pp across four comparisons.")
    if study == "factorial":
        contrasts = report["metrics"]["completion_pct"]["contrasts"]
        primary = contrasts["D-A"]
        close(primary["mean"], 10.069500501008205)
        close(primary["two_sided_signflip_p"], 0.25)
        require(primary["positive"] == 3 and primary["negative"] == 2, "Seed signs changed")
        lo, hi = primary["descriptive_95"]
        return ("Factorial | 20 models, 1,000 evaluations. Both updates vs neither.\n"
                f"  Completion: {primary['mean']:+.5f} pp, descriptive 95% interval "
                f"[{lo:+.5f}, {hi:+.5f}], 3/5 positive, exact p = 0.25.")
    table = report["results"]
    require(report["counts"]["episodes"] == 5000 and len(table) == 5, "Radio count changed")
    changed = sum(t["exposure"]["D-B"]["total"]["completion_changed"] for t in table.values())
    require(changed == 10, "Radio exposure count changed")
    means = {k: t["metrics"]["completion_pct"]["contrasts"]["D-A"]["mean"]
             for k, t in table.items()}
    close(means["rm3ddpg"], -0.0036052275799917767)
    return ("Radio | 5,000 evaluations. Adding outages with shadowing held on changed "
            f"terminal completion in {changed}/1,250 pairs.\n"
            "  Shadowing and outages vs neither, completion (pp): "
            + ", ".join(f"{key} {val:+.6f}" for key, val in means.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", choices=tuple(ARCHIVES), help="Default: run all three.")
    parser.add_argument("--json", action="store_true", help="Emit full results as JSON.")
    args = parser.parse_args()
    reports = {}
    for key in ([args.study] if args.study else ARCHIVES):
        result = run(key)
        text = summary(key, result)
        if not args.json:
            print("PASS", text, flush=True)
        reports[key] = result
    if args.json:
        print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
