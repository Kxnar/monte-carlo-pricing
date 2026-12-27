"""Timing-only replay of the frozen contract-grid-v2 workloads on Linux."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import lzma
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT/"results/contract-grid-v2"
ORIGINAL = "2c8e4ab4e4c17ab4379a9ce3d3d4961ad5d05dfe"
SQUASH = "2e024046b237d2cde42fd958890a6ef5f58ad249"
MAIN = "0b91b5be7ec731c34fb7fe7c474586ba0cd1e32a"
CHECK = ("N01", "N07", "N13", "N19")
PAIRS = 64


def snapshot(revision, folder):
    # A fresh clone may have only the squash of the original branch.
    if revision == ORIGINAL and subprocess.run(
            ["git", "cat-file", "-e", ORIGINAL], cwd=ROOT, stderr=subprocess.DEVNULL).returncode:
        revision = SQUASH
    data = subprocess.check_output(["git", "archive", "--format=zip", revision, "mcpricing", "benchmarks"], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(folder)
    return revision


def inputs(folder):
    original = snapshot(ORIGINAL, folder)
    snapshot(MAIN, folder/"check")
    (folder/"check/mcpricing").rename(folder/"checked_pricing")
    source = (V2/"runs.json.xz").read_bytes()
    record = json.loads(lzma.decompress(source))
    for filename, digest in record["source"].items():
        if hashlib.sha256((folder/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong source for {filename}")
    sobol = "data/joe_kuo_260.txt"
    if (folder/"mcpricing"/sobol).read_bytes() != (folder/"checked_pricing"/sobol).read_bytes():
        raise ValueError("Direction numbers changed")
    sys.path.insert(0, str(folder))
    packages = [importlib.import_module(f"{pkg}.prepared") for pkg in ("mcpricing", "checked_pricing")]
    from mcpricing.gbm import AsianPut
    from mcpricing.workbench_common import stable_seed
    with (V2/"contracts.csv").open() as file:
        published = {(r["id"], r["method"]): r for r in csv.DictReader(file)}
    jobs = {}
    for case in record["cases"]:
        name = case["name"]
        put = AsianPut(**case["put"])
        jobs[name] = {}
        for method, row in case["methods"].items():
            saved = published[name, method]
            paths = int(saved["paths"])
            slope = row["fits"][-1][0] if row["fits"] else None
            if len(row["holdout"]) != PAIRS or paths != 2**(3+len(row["pilots"])):
                raise ValueError("Incomplete v2 workload")
            keys = record["seed"], name, "MC" if method in ("MC", "split") else "Sobol"
            seeds = [stable_seed(*keys, "holdout", i) for i in range(PAIRS)]
            setups = [(p.prepare, p.GBM(**case["model"]), put, method) for p in packages]
            jobs[name][method] = (setups, paths, slope, seeds, stable_seed(*keys, "warm", 0),
                                  stable_seed(*keys, "fit", 0))
    return jobs, dict(original=original, main=MAIN, v2_sha256=hashlib.sha256(source).hexdigest())


def mains():
    return any((p.parent/"type").read_text().strip() == "Mains" and p.read_text().strip() == "1"
               for p in Path("/sys/class/power_supply").glob("*/online"))


def quiet_start():
    readings = []
    while True:
        now = time.monotonic()
        load = os.getloadavg()[0]
        if load < 1 and mains():
            readings.append((now, load))
            if now-readings[0][0] >= 120:
                return [[round(t-readings[0][0], 3), round(v, 4)] for t, v in readings]
        else:
            readings.clear()
        time.sleep(1)


def call(fn, *args, **kwargs):
    while (load := os.getloadavg()[0]) > 2.5:
        time.sleep(5)
    start = time.perf_counter_ns()
    value = fn(*args, **kwargs)
    return value, time.perf_counter_ns()-start, round(load, 4)


def trials(jobs, check=False):
    # No prices or errors enter the report. Retain timings even for published misses.
    prepared = {}
    rows = {m: [] for m in jobs}
    for m, (setups, _, _, _, warm, _) in jobs.items():
        for version in range(2 if check else 1):
            fn = call(*setups[version])[0]
            call(fn, 256, warm, 1.)
            prepared[m, version] = fn
    for stage in (("check",) if check else ("repeat", "first")):
        for i in range(PAIRS):
            if not mains():
                raise RuntimeError("Lost mains power")
            for m in (jobs if i % 2 == 0 else reversed(jobs)):
                setups, paths, slope, seeds, _, fit_seed = jobs[m]
                args = paths, seeds[i], slope
                if stage == "repeat":
                    rows[m].append(list(call(prepared[m, 0], *args)[1:]))
                elif stage == "first":
                    fn, setup, load = call(*setups[0])
                    _, first, first_load = call(fn, *args)
                    # Keep the published coefficient even when timing a fresh fit.
                    fit = call(fn, 65536 if m == "MC" else paths, fit_seed, fit=True)[1:] if slope is not None else [0, None]
                    rows[m][i].extend([setup, load, first, first_load, *fit])
                else:
                    pair = [None, None]
                    for version in ((0, 1) if i % 2 == 0 else (1, 0)):
                        _, setup, load = call(*setups[version])
                        pair[version] = [setup, load, *call(prepared[m, version], *args)[1:]]
                    rows[m].append(pair)
    return rows


def run(output, lock, cpu):
    import fcntl
    if any(os.getenv(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("Use one thread")
    os.sched_setaffinity(0, {cpu})
    info = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    governor = info/"cpufreq/scaling_governor"
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        jobs, data = inputs(Path(tmp))
        if len(list(Path("/proc/self/task").iterdir())) != 1:
            raise RuntimeError("Expected a single thread")
        data.update(cpu=cpu, core=int((info/"topology/core_id").read_text()), pairs=PAIRS,
                    python=platform.python_version(), numpy=np.__version__, governor=governor.read_text().strip(),
                    columns=["repeat_ns", "load", "setup_ns", "load", "first_ns", "load", "fit_ns", "load"],
                    check_columns=["setup_ns", "load", "repeat_ns", "load"], cases={}, check={})
        with (output/"journal.jsonl").open("x") as journal, lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            print("Waiting for two minutes below 1 on mains", flush=True)
            data["before"] = quiet_start()
            data["start"] = datetime.now(timezone.utc).isoformat()
            print(data["start"], "starting", flush=True)
            for stage, names in (("cases", jobs), ("check", CHECK)):
                for name in names:
                    result = trials(jobs[name], stage == "check")
                    data[stage][name] = result
                    journal.write(json.dumps([stage, name, result])+"\n")
                    journal.flush()
                    print(stage, name, flush=True)
            data["end"] = datetime.now(timezone.utc).isoformat()
            data["final_governor"] = governor.read_text().strip()
            data["mains_at_end"] = mains()
    with lzma.open(output/"timings.json.xz", "xt") as file:
        json.dump(data, file, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    run(args.output, args.lock, args.cpu)
