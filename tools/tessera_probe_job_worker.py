#!/usr/bin/env python3
"""Detached worker that runs a recorded Tessera probe command to completion."""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record_path', type=Path)
    args = parser.parse_args()

    record = json.loads(args.record_path.read_text(encoding='utf-8'))
    log_path = Path(record['log_file'])
    with log_path.open('ab') as log_file:
        completed = subprocess.run(
            record['command'],
            cwd=record['repo_root'],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False)

    record['finished_at_utc'] = _utc_now()
    record['exit_code'] = completed.returncode
    record['status'] = ('completed' if completed.returncode == 0 else 'failed')
    args.record_path.write_text(json.dumps(record, indent=2) + '\n',
                                encoding='utf-8')


if __name__ == '__main__':
    main()
