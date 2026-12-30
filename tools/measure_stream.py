"""Measures the latency of reconstruction during a scan and writes docs/results/stream.csv.

usage: KLENS_CACHE=<directory with radial.problem> python3 tools/measure_stream.py [--rounds N]

The settings run in turn, so that a change of the clocks touches all of them. Compare only rows
with an error of at most 1e-2.
"""

import argparse
import os
from pathlib import Path

import quiet

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "build" / "bench_stream"
COLUMNS = (
    "case,method,tolerance,upsampling,spread_method,iterations,frames,median_ms,p99_ms,max_ms,"
    "setup_ms,peak_mib,error"
)
FRAMES = {"radial": "300", "volume64": "300", "slab": "300", "volume128": "60"}
METHODS = [("klens", tolerance, "1.25", "0") for tolerance in ("1e-2", "1e-3", "1e-4")]
for spread in ("2", "3"):
    METHODS += [("pair", t, "1.25", spread) for t in ("5e-2", "2e-2", "1e-2", "1e-3")]
    METHODS += [("pair", "1e-3", "2", spread)]
    METHODS += [("padded", *s, spread) for s in (("1e-3", "1.25"), ("1e-4", "1.25"))]
    METHODS += [("padded", *s, spread) for s in (("1e-4", "2"), ("1e-5", "2"))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    options = parser.parse_args()
    env = {"OMP_NUM_THREADS": "6"} | os.environ
    rows = []
    for case, frames in FRAMES.items():
        for _ in range(options.rounds):
            for method in METHODS:
                done = quiet.run([BENCH, case, *method, frames], env)
                failed = f"{case},{','.join(method)},failed: {done.stderr.strip()}"
                rows.append(failed if done.returncode else done.stdout.strip())
                print(rows[-1], flush=True)
    (ROOT / "docs" / "results" / "stream.csv").write_text("\n".join([COLUMNS, *rows]) + "\n")


if __name__ == "__main__":
    main()
