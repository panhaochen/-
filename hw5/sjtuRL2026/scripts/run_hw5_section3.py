"""Run the required Section 3 experiments with distinct datasets and logs.

Run from hw5: .venv/bin/python sjtuRL2026/scripts/run_hw5_section3.py --jobs 6
Completed experiments with matching code, config and dataset hashes are reused.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import yaml


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    output = root / "results" / "section3"
    output.mkdir(parents=True, exist_ok=True)
    config_dir = root / "experiments" / "section3"
    config_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    records = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    lock = threading.Lock()
    code_paths = sorted((root / "sjtuRL2026" / "agents").glob("*.py")) + [
        root / "sjtuRL2026/scripts/run_hw5_offline.py",
        root / "sjtuRL2026/scripts/run_hw5_explore.py",
    ]
    code_hash = hashlib.sha256(b"".join(p.read_bytes() for p in code_paths)).hexdigest()
    environment = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR="/tmp/sjtu-hw5-mpl",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def task(name, kind, source, **changes):
        config = yaml.safe_load((root / source).read_text())
        config.update(changes)
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return name, kind, path, config

    def run(spec):
        name, kind, config_path, config = spec
        config_hash = sha256(config_path)
        dataset_path = root / "datasets" / f"{config['dataset_name']}.pkl"
        previous = records.get(name, {})
        if (previous.get("status") == "complete" and previous.get("code_sha256") == code_hash
                and previous.get("config_sha256") == config_hash and dataset_path.exists()
                and previous.get("dataset_sha256") == sha256(dataset_path)
                and Path(previous.get("scalar_log", "missing")).is_file()):
            print(f"Reusing {name}", flush=True)
            return previous
        prefix = "hw5_explore_" if kind == "explore" else "hw5_offline_"
        run_name = f"section3_{name}"
        command = [sys.executable, "-u", f"sjtuRL2026/scripts/run_hw5_{kind}.py", "-cfg",
                   str(config_path.relative_to(root)), "--dataset_dir", "datasets", "--seed", "1",
                   "--no_gpu", "--run_name", run_name, "--log_interval", "100"]
        console_path = output / f"{name}.log"
        record = {"status": "running", "kind": kind, "config": str(config_path.relative_to(root)),
                  "config_sha256": config_hash, "code_sha256": code_hash, "seed": 1,
                  "dataset": str(dataset_path.relative_to(root)), "command": command,
                  "console_log": str(console_path.relative_to(root))}

        def save():
            with lock:
                records[name] = record
                temporary = manifest_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(records, indent=2) + "\n")
                temporary.replace(manifest_path)

        save()
        started = time.perf_counter()
        with console_path.open("w") as stream:
            result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        record.update(elapsed_seconds=round(time.perf_counter() - started, 2), exit_code=result.returncode)
        logs = sorted((root / "data").glob(f"{prefix}{run_name}_*/scalar_data.jsonl"), key=lambda p: p.stat().st_mtime)
        if result.returncode == 0 and logs:
            record.update(status="complete", dataset_sha256=sha256(dataset_path),
                          scalar_log=str(logs[-1].relative_to(root)))
        else:
            record["status"] = "failed"
        save()
        print(f"{name}: {record['status']} ({record['elapsed_seconds']} s)", flush=True)
        if record["status"] != "complete":
            raise RuntimeError(f"{name} failed; see {console_path}")
        return record

    exploration = [task(f"medium_rnd_n{size}", "explore", "experiments/exploration/pointmass_medium_rnd.yaml",
                        total_steps=size, dataset_name=f"pointmass_medium_rnd_n{size}_seed1")
                   for size in (1000, 5000, 10000, 20000)]
    offline = []
    # Start the larger actor/value experiments first when workers become free.
    for difficulty, method in (("hard", "iql"), ("hard", "awac"), ("medium", "iql"),
                               ("hard", "cql"), ("hard", "dqn"), ("easy", "dqn"),
                               ("easy", "cql"), ("medium", "dqn")):
        offline.append(task(f"{difficulty}_{method}", "offline", f"experiments/offline/pointmass_{difficulty}_{method}.yaml"))
    for alpha in (0, 0.1, 1, 10):
        offline.append(task(f"medium_cql_alpha{alpha}", "offline", "experiments/offline/pointmass_medium_cql.yaml", cql_alpha=float(alpha)))
    for size in (1000, 5000, 10000, 20000):
        offline.append(task(f"medium_cql_n{size}", "offline", "experiments/offline/pointmass_medium_cql.yaml",
                            dataset_name=f"pointmass_medium_rnd_n{size}_seed1"))
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(run, exploration))
        list(pool.map(run, offline))
    print("Section 3 experiments complete. Manifest:", manifest_path, flush=True)


if __name__ == "__main__":
    main()
