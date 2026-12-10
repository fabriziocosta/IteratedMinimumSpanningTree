"""Execute the 71-input Mac campaign, checkpointing each dataset/notebook pair."""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import traceback

from anchormap_inputs import ALL, HERE, input_id


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def env_for(dataset, full):
    updates = dict(IMSTE_BENCH_DATASETS=dataset, IMSTE_BENCH_MODE="full" if full else "smoke",
                   IMSTE_SPEED_PROFILE="compare" if full else "smoke",
                   IMSTE_LANDMARK_MODE="compare" if full else "smoke",
                   IMSTE_LANDMARK_FULL_INPUTS="1" if full else "0", MPLBACKEND="Agg")
    if full:
        updates.update(IMSTE_BENCH_METHODS=None, IMSTE_BENCH_MAX_POINTS=None)
    before = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main():
    import nbformat
    from nbclient import NotebookClient

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--kernel", default="imste-benchmark")
    ap.add_argument("--dataset", action="append", choices=ALL)
    ap.add_argument("--notebook", action="append", choices=tuple(f"{i:02}" for i in range(1, 9)))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()
    run = args.run_dir.expanduser().resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Advisory lock releases even if the process is killed.
    import fcntl
    lock = (run / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error(f"A coordinator is already running in {run}")
    paths = {p.name[:2]: p for p in sorted(HERE.glob("0*.ipynb"))}
    order = args.notebook or ["01", "03", "07", "02", "04", "06", "08", "05"]
    names = args.dataset or list(ALL)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    config = dict(revision=revision, kernel=args.kernel, mode="smoke" if args.smoke else "full",
                  allow_rebuilt=os.environ.get("IMSTE_ANCHORMAP_ALLOW_REBUILT") == "1",
                  notebooks=order, datasets=names)
    status_path = run / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {
        "config": config, "created_at": now(), "rows": {}
    }
    if status["config"] != config:
        ap.error("Configuration or revision changed; use the original worktree or a new run folder.")
    rows = status["rows"]

    def checkpoint():
        status.update(last_checked=now(), pid=os.getpid(),
                      missing=[n for n in names if not input_id(n)])
        temp = status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(status, indent=2) + "\n")
        temp.replace(status_path)

    status["state"] = "running"
    checkpoint()
    for number in order:
        path = paths[number]
        for name in names:
            source_id = input_id(name)
            if not source_id:
                continue
            key = f"{number}/{name}"
            item = rows.get(key, {})
            if item.get("state") == "complete" or (item.get("state") == "failed" and not args.retry_failed):
                continue
            rows[key] = item = dict(state="running", started_at=now(),
                                    attempts=int(item.get("attempts", 0)) + 1, input_id=source_id)
            status["current"] = key
            checkpoint()
            print(now(), "BEGIN", key, flush=True)
            nb = nbformat.read(path, as_version=4)
            # For quality plots/tables use a run-local output directory and one shared embedding cache.
            # Cache keys include hashes of the exact input, source and dependency versions.
            output = run / "reports"
            for cell in nb.cells:
                if cell.cell_type == "code" and ("import benchmark_common as bc" in cell.source or "from benchmark_common import" in cell.source):
                    # Put these imports before setup so timing output config also uses the run directory.
                    cell.source = (
                        "from pathlib import Path as _RunPath\n"
                        "import sys as _RunSys\n"
                        f"_RunSys.path.insert(0, {str(HERE)!r})\n"
                        "import benchmark_common as _run_bc\n"
                        f"_run_bc.RESULTS = _RunPath({str(output)!r})\n" + cell.source
                    )
                    break

            def on_cell(cell, cell_index, **kwargs):
                item.update(cell=cell_index + 1, cell_started_at=now())
                checkpoint()

            try:
                with env_for(name, not args.smoke):
                    NotebookClient(nb, timeout=60 * 60 * 24, kernel_name=args.kernel,
                                   resources={"metadata": {"path": str(HERE)}},
                                   on_cell_start=on_cell).execute()
                if number == "05":
                    from anchormap_inputs import result_suffix
                    with env_for(name, not args.smoke):
                        tag = result_suffix("smoke" if args.smoke else "compare", (source_id,))
                    timing_folder = output / ("05_speed_" + tag)
                    failures = {}
                    for filename in ("warm_fit_trials.csv", "peak_memory_trials.csv"):
                        with (timing_folder / filename).open() as f:
                            failed = [r for r in csv.DictReader(f) if r["status"] != "ok"]
                        if failed:
                            failures[filename] = {method: sum(r["method"] == method for r in failed)
                                                  for method in sorted({r["method"] for r in failed})}
                    if failures:
                        item["method_failures"] = failures
                item["state"] = "complete"
            except Exception as exc:
                item.update(state="failed", error=repr(exc)[-2000:])
                traceback.print_exc()
            finally:
                item["finished_at"] = now()
                saved = run / "notebooks" / name
                saved.mkdir(parents=True, exist_ok=True)
                nbformat.write(nb, saved / path.name)
                checkpoint()
                print(now(), item["state"], key, flush=True)

    status["current"] = None
    checkpoint()
    expected = len(order) * len(names)
    complete = sum(row["state"] == "complete" for row in rows.values())
    status["state"] = ("complete" if complete == expected else
                       "needs_review" if any(r["state"] == "failed" for r in rows.values())
                       else "waiting_for_inputs")
    if status["state"] == "complete":
        status["finished_at"] = now()
    checkpoint()
    print(now(), status["state"], complete, "/", expected, flush=True)


if __name__ == "__main__":
    main()
