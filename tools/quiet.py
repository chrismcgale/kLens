"""Runs a benchmark only while no other program uses the GPU."""

import subprocess
import time

LIMIT = 5  # percent of the GPU that another program may use


def others(own: int | None = None) -> bool:
    """True if a program other than process `own` uses the GPU now."""
    text = subprocess.run(
        ["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True, text=True, check=True
    ).stdout
    rows = [line.split() for line in text.splitlines() if not line.startswith("#")]
    return any(r[1] != str(own) and r[3].isdigit() and int(r[3]) > LIMIT for r in rows)


def run(command, env) -> subprocess.CompletedProcess:
    """Waits for a free GPU, and repeats the run if another program used the GPU meanwhile."""
    while True:
        while any([others(), time.sleep(1), others()]):
            time.sleep(10)
        with subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as process:
            quiet = True
            while process.poll() is None:
                quiet = quiet and not others(process.pid)
                time.sleep(0.5)
            out, error = process.communicate()
        if quiet:
            return subprocess.CompletedProcess(command, process.returncode, out, error)
        print("disturbed, run again:", *command[1:], flush=True)
