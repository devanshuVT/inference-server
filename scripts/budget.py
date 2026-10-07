#!/usr/bin/env python3
"""Run a command, terminating its process group before project storage reaches 15 GB."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
limit = 14_000_000_000  # One GB of headroom for downloads between checks.
def usage():
    # uv renames/removes temporary download files while du walks the tree.
    # Retry transient file-disappearance failures instead of aborting installation.
    for _ in range(3):
        result = subprocess.run(["du", "-s", "-B1", str(root)], capture_output=True)
        if result.returncode == 0:
            return int(result.stdout.split()[0])
        time.sleep(0.1)
    raise RuntimeError(result.stderr.decode())
if usage() >= limit:
    raise SystemExit("Project is above the 14 GB safety threshold; free project caches first.")
process = subprocess.Popen(sys.argv[1:], start_new_session=True)
peak = usage()
try:
    while process.poll() is None:
        peak = max(peak, usage())
        if peak >= limit:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            raise SystemExit("Stopped command at storage safety threshold; 15 GB budget protected.")
        time.sleep(1)
except BaseException:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    raise
finally:
    print(f"Storage peak sampled: {peak / 1e9:.3f} GB", flush=True)
sys.exit(process.returncode)
