import importlib.util
from pathlib import Path

import pytest

TOOL_PATH = (Path(__file__).resolve().parents[1]
             / 'tools/pre_register_tessera_replacement.py')
SPEC = importlib.util.spec_from_file_location(
    'pre_register_tessera_replacement', TOOL_PATH)
PRE_REGISTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PRE_REGISTER)


def _manifest_file_records():
    return {
        label: {
            'path': f'/{label}',
            'sha256': '0' * 64,
            'bytes': 1,
        }
        for label in PRE_REGISTER.REQUIRED_FILE_LABELS
    }


def test_manifest_requires_every_registered_input_artifact():
    records = _manifest_file_records()
    PRE_REGISTER._validate_manifest_file_records({'files': records})

    records.pop('freeze_batch_norm_hook')
    with pytest.raises(ValueError, match='freeze_batch_norm_hook'):
        PRE_REGISTER._validate_manifest_file_records({'files': records})


def test_manifest_rejects_malformed_file_records():
    records = _manifest_file_records()
    records['official_checkpoint'].pop('sha256')

    with pytest.raises(ValueError, match='malformed file record'):
        PRE_REGISTER._validate_manifest_file_records({'files': records})
