"""Run a job list (jobs/<stage>.txt) locally with N concurrent single-threaded processes (no SLURM / GNU parallel needed).

  python scripts/run_jobs_local.py jobs/predict.txt -j 18
  python scripts/run_jobs_local.py jobs/rashomon.txt -j 18 --lines 1-30     # subset (1-based, inclusive)

Each line is an independent, resumable `python -m pd_eeg ...` command (see scripts/make_job_lists.py); the leading
`python` is replaced by the interpreter running this script so the locked environment is used. One BLAS thread per job.
Per-job logs: logs/<stage>/<line>.log. Summary: logs/<stage>/summary.json. Re-running is safe (finished partitions skip).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse_lines(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [i for i in out if 1 <= i <= n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("joblist")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--lines", default=None)
    a = ap.parse_args()
    jl = Path(a.joblist)
    cmds = [c for c in jl.read_text().splitlines() if c.strip()]
    todo = parse_lines(a.lines, len(cmds))
    logdir = Path("logs") / jl.stem
    logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    def run(i: int):
        argv = shlex.split(cmds[i - 1])
        if argv[0] in ("python", "python3"):
            argv[0] = sys.executable
        t = time.time()
        with open(logdir / f"{i:05d}.log", "w") as fh:
            fh.write(cmds[i - 1] + "\n")
            fh.flush()
            rc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        return i, rc, time.time() - t

    t0, res = time.time(), {}
    print(f"{jl}: {len(todo)} job(s), {a.jobs} concurrent", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for fut in as_completed([ex.submit(run, i) for i in todo]):
            i, rc, dt = fut.result()
            res[i] = dict(rc=rc, seconds=round(dt, 1))
            done = len(res)
            print(f"[{done}/{len(todo)}] line {i} rc={rc} {dt:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    failed = sorted(i for i, r in res.items() if r["rc"] != 0)
    (logdir / "summary.json").write_text(json.dumps(dict(joblist=str(jl), n=len(todo), failed=failed,
                                                         wall_seconds=round(time.time() - t0, 1), results=res), indent=2))
    print(f"done: {len(todo) - len(failed)} ok, {len(failed)} failed {failed[:20]}; logs in {logdir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
