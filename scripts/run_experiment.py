"""Runner wrapper: executes an experiment script and writes stdout+stderr to a log file."""
import subprocess, sys, pathlib

script = sys.argv[1]
log    = pathlib.Path(sys.argv[2])
log.parent.mkdir(parents=True, exist_ok=True)

env = {"PYTHONPATH": "src", "PYTHONUNBUFFERED": "1"}
import os
env = {**os.environ, **env}

with open(log, "w", encoding="utf-8", buffering=1) as fh:
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-u", script],
        stdout=fh, stderr=fh, env=env, text=True,
    )

print(f"EXIT {proc.returncode}  →  {log}")
sys.exit(proc.returncode)
