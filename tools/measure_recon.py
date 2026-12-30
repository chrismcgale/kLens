"""Runs bench_recon for all cases and methods and writes docs/results/recon.csv.

usage: KLENS_CACHE=<directory for the exact results> python3 tools/measure_recon.py [--threads N]
           [--recon] [--measured NAME ... --out FILE.csv [--flat]]

--measured takes problem files of tools/mri_problem.py in KLENS_CACHE, and times full
reconstructions. The image error is then the difference from a cuFINUFFT reconstruction at a
tolerance of 1e-5 with upsampling 2. --flat selects the settings for 2D problems.

The first run computes the exact results in double precision on the CPU, which takes some minutes.
The methods run in turn, for two rounds, so that a change of the clocks touches all of them.
"""

import argparse
import os
import struct
from pathlib import Path

import quiet

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "build" / "bench_recon"
COLUMNS = (
    "case,method,tolerance,upsampling,setting,batch,runs,apply_ms,apply_min_ms,apply_max_ms,"
    "setup_s,peak_mib,inputs_mib,error,rhs_s,iterations,total_s,image_error"
)
CASES = ["large", "large/4", "large/16", "large/64"]
# Tolerance, upsampling, spread method (cuFINUFFT) or skipped axes (VkFFT), coils in one batch.
# The fastest settings that we found. Compare only rows with an error of at most 1e-3.
METHODS = {
    "klens": [("1e-3", "1.25", "0", "1")],
    "vkfft": [("3e-4", "1.25", "5", "1"), ("3e-4", "1.25", "7", "1")],  # 7 gives a wrong result
    "cufft": [("3e-4", "1.25", "3", "1")],
    "pair": [
        ("1e-2", "1.25", "3", "1"),
        ("1e-3", "1.25", "3", "1"),
        ("1e-3", "1.25", "3", "4"),
        ("8e-4", "1.25", "3", "1"),
        ("8e-4", "1.25", "3", "4"),
        ("1e-3", "2", "3", "1"),
    ],
}

# Measured data. For the first three the tolerance sets only the cost of the set-up, and noise needs
# a more accurate operator than the smooth phantom.
MEASURED_METHODS = {
    "klens": [("1e-3", "1.25", "0", "1"), ("1e-4", "1.25", "0", "1")],
    "vkfft": [
        *[(tolerance, "1.25", "5", "1") for tolerance in ("1e-4", "3e-4", "1e-3", "3e-3")],
        ("1e-4", "1.25", "7", "1"),  # gives a wrong result
    ],
    "cufft": [(tolerance, "1.25", "3", "1") for tolerance in ("1e-4", "3e-4", "1e-3", "3e-3")],
    "pair": [
        ("1e-2", "1.25", "3", "1"),
        ("3e-3", "1.25", "3", "1"),
        ("1e-3", "1.25", "3", "1"),
        ("8e-4", "1.25", "3", "4"),
        ("1e-4", "1.25", "3", "1"),
    ],
}
# 2D: {all} is the number of coils.
FLAT_METHODS = {
    "klens": [("1e-3", "1.25", "0", "1"), ("1e-4", "1.25", "0", "1")],
    "vkfft": [("1e-5", "2", axes, "{all}") for axes in ("0", "1")],
    "cufft": [("1e-5", "2", "3", "{all}")],
    "pair": [
        (tolerance, up, method, batch)
        for tolerance, up in (("5e-4", "1.25"), ("1e-3", "2"), ("1e-4", "2"))
        for method in ("2", "3")
        for batch in ("1", "{all}")
    ],
}


def run(env, *args):
    done = quiet.run([BENCH, *args], env)
    if done.returncode:
        return f"{args[0]},{args[1]},failed: {done.stderr.strip().splitlines()[-1]}"
    return done.stdout.strip()


def coils(path):
    with open(path, "rb") as f:
        return str(struct.unpack("5q", f.read(40))[3])


def measure(env, name, rounds, flat, only):
    """Full reconstructions of one problem file, against an accurate one from cuFINUFFT."""
    cache = Path(env["KLENS_CACHE"])
    case = "@" + name
    if not (cache / f"{case}.ref").exists():
        run(env, case, "reference")
    truth = cache / f"{name}.image"
    if not truth.exists():
        settings = ("1e-5", "2", "3", "1", "1", "30")
        print(run(env | {"KLENS_IMAGE": str(truth)}, case, "pair", *settings))
    env = env | {"KLENS_TRUTH": str(truth)}
    batch = coils(cache / f"{name}.problem")
    rows = []
    for _ in range(rounds):
        for method, settings in (FLAT_METHODS if flat else MEASURED_METHODS).items():
            if only and method not in only:
                continue
            for setting in settings:
                setting = [batch if value == "{all}" else value for value in setting]
                rows.append(run(env, case, method, *setting, "51" if flat else "7", "30"))
                print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--recon", action="store_true", help="full reconstructions of `large` only")
    parser.add_argument("--measured", nargs="+", metavar="NAME")
    parser.add_argument("--out", default="recon_measured.csv")
    parser.add_argument("--methods", nargs="+", help="only these methods of --measured")
    parser.add_argument("--flat", action="store_true", help="settings for 2D problems")
    options = parser.parse_args()
    env = os.environ | {"OMP_NUM_THREADS": str(options.threads)}
    if options.measured:
        rows = []
        for name in options.measured:
            rows += measure(env, name, options.rounds, options.flat, options.methods)
        out = ROOT / "docs" / "results" / options.out
        out.write_text("\n".join([COLUMNS, *rows]) + "\n")
        return
    rows = []
    for case in ["large"] if options.recon else CASES:
        exact = Path(env["KLENS_CACHE"]) / f"{case.replace('/', '-')}.ref"
        if not exact.exists():
            run(env, case, "reference")
        for _ in range(options.rounds):
            for method, settings in METHODS.items():
                for setting in settings:
                    if options.recon and setting != settings[0]:
                        continue
                    tail = ["7", "30"] if options.recon else ["7"]
                    rows.append(run(env, case, method, *setting, *tail))
                    print(rows[-1], flush=True)
    name = "recon_full.csv" if options.recon else "recon.csv"
    (ROOT / "docs" / "results" / name).write_text("\n".join([COLUMNS, *rows]) + "\n")


if __name__ == "__main__":
    main()
