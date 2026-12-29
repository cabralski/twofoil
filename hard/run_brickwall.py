"""Safe subprocess harness for running the `hard/` brickwall suite.

Enforces a strict per-benchmark timeout and virtual-memory limit (RLIMIT_AS on
Linux) so brickwall cases cannot hang or OOM-kill your workstation.

Examples:
    .venv/bin/python hard/run_brickwall.py --explain-only
    .venv/bin/python hard/run_brickwall.py --timeout 5 --mem-mb 2048
"""

from __future__ import annotations

import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


HARD_DIR = Path(__file__).resolve().parent

BENCHMARKS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("25x25 Nonogram (count)", "01_nonogram_25x25.py", ("--size", "25", "--query", "count")),
    ("100-var Random 3-SAT (#SAT)", "02_random_3sat_100.py", ("--vars", "100", "--query", "count")),
    ("64-bit PRESENT-16 (preimage)", "03_cipher_64bit.py", ("--rounds", "16", "--mode", "preimage", "--query", "count")),
    ("15x15 Grid Reliability (prob)", "04_grid_reliability_15x15.py", ("--rows", "15", "--cols", "15", "--query", "prob")),
)


def _limit_memory(mem_mb: int):
    def _preexec() -> None:
        if mem_mb > 0:
            limit_bytes = mem_mb * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except (ValueError, OSError):
                pass

    return _preexec


def run_case(
    label: str,
    script: str,
    extra_args: tuple[str, ...],
    *,
    explain_only: bool,
    timeout: float,
    mem_mb: int,
) -> tuple[str, str, float]:
    cmd = [sys.executable, str(HARD_DIR / script), *extra_args]
    if explain_only:
        cmd.append("--explain-only")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=_limit_memory(mem_mb) if os.name == "posix" else None,
        )
        dt = time.perf_counter() - t0
    except subprocess.TimeoutExpired as exc:
        dt = time.perf_counter() - t0
        if exc.stdout:
            out_preview = exc.stdout.decode() if isinstance(exc.stdout, bytes) else exc.stdout
            print(out_preview.strip())
        return label, f"TIMEOUT (>{timeout:.0f}s)", dt

    if proc.stdout:
        print(proc.stdout.strip())
    if proc.returncode == 0:
        return label, "EXPLAIN_OK" if explain_only else "SOLVED", dt

    stderr = (proc.stderr or "").strip()
    if "MemoryError" in stderr or proc.returncode in (-9, 137, -6):
        return label, f"OOM (cap {mem_mb} MB)", dt
    if stderr:
        print(stderr.splitlines()[-1])
    return label, f"ERROR (rc={proc.returncode})", dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run twofoil `hard/` brickwall benchmarks safely")
    parser.add_argument("--explain-only", action="store_true", help="Only run tw.explain() diagnostics")
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-case timeout in seconds (default: 10)")
    parser.add_argument("--mem-mb", type=int, default=2048, help="Per-case virtual memory cap in MB (default: 2048)")
    args = parser.parse_args()

    results: list[tuple[str, str, float]] = []
    for label, script, extra_args in BENCHMARKS:
        print("=" * 72)
        print(f"CASE: {label}")
        print("=" * 72)
        res = run_case(
            label,
            script,
            extra_args,
            explain_only=args.explain_only,
            timeout=args.timeout,
            mem_mb=args.mem_mb,
        )
        results.append(res)
        print()

    print("=" * 72)
    print(f"{'Benchmark':<34} {'Status':<22} {'Time':>10}")
    print("-" * 72)
    for label, status, dt in results:
        print(f"{label:<34} {status:<22} {dt:>9.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
