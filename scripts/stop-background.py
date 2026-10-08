#!/usr/bin/env python3
"""Stop only a recorded background launcher from this project."""
import argparse
import os
from pathlib import Path
import signal
import time

parser=argparse.ArgumentParser()
parser.add_argument('backend', choices=['custom','batched','paged','vllm'])
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
path=root/'logs'/f'{args.backend}.pid'
if not path.exists():
    raise SystemExit('No recorded background PID; use Ctrl-C for a foreground server.')
pid=int(path.read_text())
proc=Path('/proc')/str(pid)
if not proc.exists():
    path.unlink()
    raise SystemExit('Recorded server is already stopped.')
command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
expected='.venv/bin/uvicorn' if args.backend in ['custom','batched','paged'] else '.venv-vllm/bin/vllm'
if expected not in command or '.server.lock' not in command or os.getpgid(pid)!=pid or (proc/'cwd').resolve()!=root:
    raise SystemExit('PID no longer matches this project launcher; refusing to signal it.')
os.killpg(pid, signal.SIGTERM)
for _ in range(30):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        path.unlink(missing_ok=True)
        print('Server process group stopped.')
        break
    time.sleep(1)
else:
    raise SystemExit('Shutdown is still in progress; inspect logs before restarting.')
