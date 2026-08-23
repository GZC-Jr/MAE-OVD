#!/usr/bin/env python3
"""Launch one Tessera probe training job detached from the terminal session."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
YOLOW_ROOT = REPO_ROOT.parent / 'YOLO-World'
DEFAULT_PYTHONPATH = ':'.join((
    str(REPO_ROOT),
    str(YOLOW_ROOT),
    str(YOLOW_ROOT / 'third_party/mmyolo'),
    str(YOLOW_ROOT / 'third_party/mmdet'),
    str(REPO_ROOT / 'third_party/mmyolo'),
))
WORKER = Path(__file__).with_name('tessera_probe_job_worker.py')


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--log-file', required=True, type=Path)
    parser.add_argument('--pid-file', required=True, type=Path)
    parser.add_argument('--cuda-visible-devices', default='1')
    parser.add_argument('--conda-bin', default='/opt/anaconda3/bin/conda')
    parser.add_argument('--conda-env', default='maeovd-ostrack')
    parser.add_argument('--cfg-options', nargs='*', default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pid_file.exists():
        previous = json.loads(args.pid_file.read_text(encoding='utf-8'))
        previous_pid = int(previous['pid'])
        if _is_running(previous_pid):
            raise SystemExit(
                f'job already running with pid={previous_pid}: '
                f'{args.pid_file}')

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.parent.mkdir(parents=True, exist_ok=True)

    command = [
        args.conda_bin,
        'run',
        '-n',
        args.conda_env,
        'env',
        f'CUDA_VISIBLE_DEVICES={args.cuda_visible_devices}',
        f'PYTHONPATH={DEFAULT_PYTHONPATH}',
        'python',
        'tools/train.py',
        str(args.config),
        '--work-dir',
        str(args.work_dir),
    ]
    if args.cfg_options:
        command.extend(['--cfg-options', *args.cfg_options])

    record = {
        'config': str(args.config.resolve()),
        'work_dir': str(args.work_dir.resolve()),
        'log_file': str(args.log_file.resolve()),
        'repo_root': str(REPO_ROOT),
        'cuda_visible_devices': args.cuda_visible_devices,
        'command': command,
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'running',
    }
    args.pid_file.write_text(json.dumps(record, indent=2) + '\n',
                             encoding='utf-8')
    process = subprocess.Popen(
        [sys.executable, str(WORKER), str(args.pid_file)],
        cwd=REPO_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True)
    record['pid'] = process.pid
    args.pid_file.write_text(json.dumps(record, indent=2) + '\n',
                             encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
