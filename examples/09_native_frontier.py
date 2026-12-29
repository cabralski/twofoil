"""Compare the same frontier schedule with and without the optional Rust wheel."""

import statistics
import subprocess
import sys
import time

import twofoil as tw


def walk():
    state = 0
    for _ in range(40):
        state = (state * 5 + tw.choose(range(6))) % 4093
    tw.require(state == 0)


def run(enabled):
    with tw.use_native(enabled):
        return tw.count(walk, planner="trace", backend="frontier", return_stats=True)


def benchmark():
    reference, _ = run(False)
    print(f"Valid paths = {reference:,}")
    for enabled in (False, True):
        if enabled and not tw.native_available():
            print("Install the optional wheel with python -m pip install ./rust to compare Rust.")
            break
        times = []
        for _ in range(5):
            start = time.perf_counter()
            count, stats = run(enabled)
            times.append(time.perf_counter() - start)
            assert count == reference
            assert stats.execution_engine.startswith("rust_") == enabled
        print(f"{stats.execution_engine}  {statistics.median(times) * 1000:.2f} ms median  "
              f"{stats.peak_frontier_states:,} peak states")
        if sys.platform == "linux":
            # Measure the whole process in a fresh interpreter, including imports.
            rss = subprocess.check_output(
                [sys.executable, __file__, "--rss", str(int(enabled))], text=True
            )
            print(f"  Separate run peaked at {int(rss) / 1024:.2f} MiB RSS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rss"]:
        run(bool(int(sys.argv[2])))
        with open("/proc/self/status", encoding="ascii") as status:
            print(next(line.split()[1] for line in status if line.startswith("VmHWM:")))
    else:
        benchmark()
