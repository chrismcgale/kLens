"""Run the benchmarks and write their CSV output to docs/results/.

Usage: python3 tools/measure.py [--threads N] [--note TEXT]
"""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"

# name -> command: 64^3 points and 2048 samples; 256 x 256 FFT. 30 counted runs each.
BENCHMARKS = {
    "kernel_steps": ["bench_sum", "64", "2048", "30"],
    "fft": ["bench_fft", "256", "30"],
}


def query(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads")
    parser.add_argument("--note", default="", help="conditions, for example 'idle machine'")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": str(args.threads)}

    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    gpu = query(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    load = os.getloadavg()[0]
    (RESULTS / "conditions.txt").write_text(
        f"cpu: {cpu}\ngpu: {gpu}\nthreads: {args.threads}\n"
        f"load_at_start: {load:.1f}\nnote: {args.note}\n"
    )
    for name, command in BENCHMARKS.items():
        program = [str(ROOT / "build" / command[0]), *command[1:]]
        out = subprocess.run(program, capture_output=True, text=True, check=True, env=env).stdout
        (RESULTS / f"{name}.csv").write_text(out)
        print(out)


if __name__ == "__main__":
    main()
