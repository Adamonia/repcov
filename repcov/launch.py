"""Start several grid streams in parallel (one repcov.run process per stream).

Usage:
  python -m repcov.launch --plan configs/plan_pc.yaml [--device cuda] [--status] [--list]

A plan is a YAML file:
  grid: configs/grid_pc.yaml          # optional, this is the default
  streams:
    - {name: s1, blocks: [A, B], device: cuda, env: {REPCOV_THREADS: "4"}}
Optional stream keys: out, log, datasets, data_root, max_hours.
Relative paths are relative to the repo folder.
A restart resumes, because the runner skips run_keys that are already in the out file.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import run

ROOT = Path(__file__).resolve().parents[1]


def _path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_plan(path) -> dict:
    plan = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    plan["grid"] = str(_path(plan.get("grid", "configs/grid_pc.yaml")))
    grid = yaml.safe_load(Path(plan["grid"]).read_text(encoding="utf-8"))
    known = {b["name"] for b in grid["blocks"]}
    used = set()
    for s in plan["streams"]:
        s.setdefault("device", "auto")
        s.setdefault("env", {})
        s["out"] = str(_path(s.get("out", f"results/runs_pc_{s['name']}.jsonl")))
        s["log"] = str(_path(s.get("log", f"logs/{s['name']}.log")))
        bad = [b for b in s["blocks"] if b not in known]
        if bad:
            raise ValueError(f"stream {s['name']}: unknown blocks {bad}")
        dup = used & set(s["blocks"])
        if dup:
            raise ValueError(f"stream {s['name']}: blocks {sorted(dup)} are in another stream")
        used |= set(s["blocks"])
    plan["_grid"] = grid
    return plan


def stream_runs(plan: dict, stream: dict, root=None) -> list:
    """Runs of one stream: (block, config, corruption) in block order."""
    grid = dict(plan["_grid"])
    by_name = {b["name"]: b for b in grid["blocks"]}
    grid["blocks"] = [by_name[b] for b in stream["blocks"]]
    only = stream["datasets"].split(",") if isinstance(stream.get("datasets"), str) else stream.get("datasets")
    return run.expand_grid(grid, only_datasets=only, root=root or stream.get("data_root"))


def stream_status(plan: dict, stream: dict, root=None) -> dict:
    """Runs done and runs to do in the blocks of a stream (read from its out file)."""
    root = root or stream.get("data_root")
    runs = [r for r in stream_runs(plan, stream, root) if run.dataset_available(r[1]["dataset"], root)]
    keys = {run.run_key(c) for _, c, _ in runs}
    levels = run.done_levels(Path(stream["out"]))
    done = {run.run_key(c) for _, c, corr in runs if not run.missing_levels(levels, run.run_key(c), corr)}
    errors = 0
    p = Path(stream["out"])
    if p.is_file():
        seen = set()
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "error" and r.get("run_key") in keys and r["run_key"] not in seen:
                seen.add(r["run_key"])
                errors += 1
    return dict(name=stream["name"], done=len(done), total=len(keys), errors=errors)


def status_line(st: dict) -> str:
    return f"[{time.strftime('%H:%M:%S')}] {st['name']}: {st['done']}/{st['total']} runs done, {st['errors']} errors"


def command(plan: dict, stream: dict, device_override=None) -> list[str]:
    cmd = [sys.executable, "-m", "repcov.run", "--grid", plan["grid"],
           "--blocks", ",".join(stream["blocks"]), "--out", stream["out"],
           "--device", device_override or stream["device"]]
    if stream.get("datasets"):
        d = stream["datasets"]
        cmd += ["--datasets", d if isinstance(d, str) else ",".join(d)]
    if stream.get("data_root"):
        cmd += ["--data-root", str(stream["data_root"])]
    if stream.get("max_hours"):
        cmd += ["--max-hours", str(stream["max_hours"])]
    return cmd


def other_grid_running(plan: dict, quiet: float = 120.0, max_wait: float = 600.0, log=print) -> bool:
    """True if a stream log keeps changing: another grid (another window) still runs.
    A log that changed less than `quiet` seconds ago makes the launcher wait (at most max_wait seconds)."""
    logs = [Path(s["log"]) for s in plan["streams"]]
    t_end = time.time() + max_wait
    while True:
        ages = [time.time() - p.stat().st_mtime for p in logs if p.exists()]
        young = min(ages) if ages else quiet
        if young >= quiet:
            return False
        if time.time() >= t_end:
            return True
        log(f"A stream log changed {young:.0f} s ago. Another grid can still run. Waiting {quiet - young:.0f} s ...")
        time.sleep(min(15.0, quiet - young + 1.0))


def launch(plan: dict, device=None, every: float = 600.0, poll: float = 1.0, log=print,
           quiet: float = 120.0, min_age: float = 600.0) -> int:
    procs, files = {}, []
    if quiet > 0 and other_grid_running(plan, quiet=quiet, log=log):
        log("STOP: another grid still runs (its logs keep changing). Close its window, then start again.")
        return 1
    for s in plan["streams"]:
        n = run.move_superseded_ft(s["out"])
        if n:
            log(f"moved {n} fine-tune rows of an old rule from {s['out']} to results/superseded/")
    def start(s):
        Path(s["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(s["log"]).parent.mkdir(parents=True, exist_ok=True)
        f = open(s["log"], "a", encoding="utf-8")
        files.append(f)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **{k: str(v) for k, v in s["env"].items()}}
        procs[s["name"]] = subprocess.Popen(command(plan, s, device), stdout=f,
                                            stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        started[s["name"]] = time.time()

    started, closed = {}, set()
    try:
        for s in plan["streams"]:
            start(s)
            log(f"started stream {s['name']} (pid {procs[s['name']].pid}), log: {s['log']}")
        last = time.time()
        while True:
            time.sleep(poll)
            # A stream with max_hours stops after that time. If it still has runs to do, it continues
            # in a fresh process: a long-running process gets slow (seen in the BPE block).
            for s in plan["streams"]:
                name = s["name"]
                if name in closed or procs[name].poll() is None:
                    continue
                closed.add(name)
                if procs[name].returncode == 0 and s.get("max_hours") and time.time() - started[name] >= min_age:
                    st = stream_status(plan, s)
                    if st["total"] - st["done"] - st["errors"] > 0:
                        start(s)
                        closed.discard(name)
                        log(f"restarted stream {name} in a fresh process (pid {procs[name].pid})")
            if all(p.poll() is not None for p in procs.values()):
                break
            if time.time() - last >= every:
                last = time.time()
                for s in plan["streams"]:
                    log(status_line(stream_status(plan, s)))
    except KeyboardInterrupt:
        log("Ctrl+C: stopping all streams. Start again to resume.")
        stop_all(procs)
        return 130
    finally:
        for f in files:
            f.close()
    for s in plan["streams"]:
        log(status_line(stream_status(plan, s)))
    failed = [n for n, p in procs.items() if p.returncode != 0]
    if failed:
        log(f"FAILED streams: {failed}. See the log files.")
    return 1 if failed else 0


def stop_all(procs: dict, wait: float = 20.0) -> None:
    for p in procs.values():
        if p.poll() is None:
            p.terminate()
    end = time.time() + wait
    for p in procs.values():
        try:
            p.wait(timeout=max(0.1, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def print_plan_list(plan: dict, timing: dict, root=None) -> dict:
    """Hours per stream and per phase. Wall time = max over streams (streams run in parallel)."""
    phases = {b["name"]: b.get("phase") for b in plan["_grid"]["blocks"]}
    stream_h, phase_h = {}, {}
    print(f"{'stream':<16}{'device':<7}{'runs':>7}{'hours':>9}   blocks (cumulative hours)")
    for s in plan["streams"]:
        dev = s["device"] if s["device"] != "auto" else "cuda"
        runs = stream_runs(plan, s, root)
        est = run.estimate_all(runs, timing, dev, root)
        per_block = {}
        for (b, _, _), e in zip(runs, est):
            per_block[b] = per_block.get(b, 0.0) + e
        cum, parts = 0.0, []
        for b in s["blocks"]:
            cum += per_block.get(b, 0.0)
            parts.append(f"{b} {cum / 3600:.1f}")
            ph = phases.get(b)
            phase_h.setdefault(ph, {}).setdefault(s["name"], 0.0)
            phase_h[ph][s["name"]] += per_block.get(b, 0.0)
        stream_h[s["name"]] = cum
        print(f"{s['name']:<16}{dev:<7}{len(runs):>7}{cum / 3600:>9.2f}   " + ", ".join(parts))
    out = {}
    for ph in sorted(k for k in phase_h if k is not None):
        wall = max(phase_h[ph].values()) / 3600
        out[ph] = wall
        detail = ", ".join(f"{n} {h / 3600:.1f}" for n, h in phase_h[ph].items())
        print(f"PHASE {ph} wall time: {wall:.2f} h  ({detail})")
    total = max(stream_h.values()) / 3600
    out["total"] = total
    print(f"TOTAL wall time: {total:.2f} h (max over streams); sum of streams: {sum(stream_h.values()) / 3600:.2f} h")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Start the streams of a plan in parallel.")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda", "auto"],
                    help="override the device of every stream (for example cpu for a dry run)")
    ap.add_argument("--status", action="store_true", help="print the status and exit")
    ap.add_argument("--list", action="store_true", help="print estimated hours and exit")
    ap.add_argument("--status-every", type=float, default=600.0, help="seconds between status lines")
    ap.add_argument("--timing", default=str(ROOT / "configs" / "timing.yaml"))
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    plan = load_plan(a.plan)
    if a.data_root:
        for s in plan["streams"]:
            s["data_root"] = a.data_root
    if a.status:
        for s in plan["streams"]:
            print(status_line(stream_status(plan, s)))
        return 0
    if a.list:
        timing = yaml.safe_load(Path(a.timing).read_text(encoding="utf-8"))
        print_plan_list(plan, timing, a.data_root)
        return 0
    return launch(plan, a.device, a.status_every)


if __name__ == "__main__":
    sys.exit(main())
