"""Run all independently implemented revision checks and record provenance."""
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from src.loader import verify_confirm_hash

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/revision'


def reference_hashes():
    paths = [RESULTS / 'revision_summary.md']
    for number in [1, 3, 4, 5]:
        paths.extend(sorted(RESULTS.glob(f'R{number}*.csv')))
    paths.append(RESULTS / 'R5c_hypothesis_diff.txt')
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    before = verify_confirm_hash()
    assert len(before) == 7 and all(before.values())
    refs = reference_hashes()
    for name in ['r1', 'r3', 'r4', 'r5']:
        importlib.import_module(f'src.codex_revision.{name}').main()
    after = verify_confirm_hash()
    assert before == after
    assert refs == reference_hashes(), 'Reference results changed during verification'
    manifest = {
        'date_kst': '2026-12-12',
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'analysis_specification': 'results/revision/revision_summary.md',
        'data_access': 'src.loader.load and src.loader.load_confirm',
        'confirmation_hashes_before': before, 'confirmation_hashes_after': after,
        'reference_sha256': refs,
        'packages': {p: importlib.metadata.version(p)
                     for p in ['numpy', 'pandas', 'scipy', 'linearmodels']},
        'python': sys.version,
    }
    out = RESULTS / 'codex'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'verification_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Revision verification completed; seven confirmation hashes and reference files unchanged.')


if __name__ == '__main__':
    main()
