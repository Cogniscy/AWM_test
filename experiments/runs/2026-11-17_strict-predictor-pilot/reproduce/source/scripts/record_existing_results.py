"""Register retained audit evidence and repeat the lightweight repository checks.

Only run after preparing the corresponding result directories. Existing
manifests are not overwritten unless --refresh is explicitly given.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

from research_common import ROOT, artifact_inventory, code_snapshot, environment, save_json, sha256, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    audit = ROOT / 'experiments/runs/2026-11-16_corpus-audit'
    checks = ROOT / 'experiments/runs/2026-11-16_repository-checks'
    legacy = ROOT / 'experiments/imported/legacy-classifier-recovery'
    for run in (audit, checks, legacy):
        if (run / 'manifest.json').exists() and not args.refresh:
            raise SystemExit(f'Existing manifest: {run}; use --refresh only after reviewing changed artifacts.')
    env = environment()
    (checks / 'results').mkdir(exist_ok=True)
    command_env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    command = [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v']
    tested = subprocess.run(command, cwd=ROOT, env=command_env, capture_output=True)
    (checks / 'results/unittest.txt').write_bytes(tested.stdout + tested.stderr)
    if tested.returncode:
        raise SystemExit('Repository tests failed; inspect results/unittest.txt')
    command = [sys.executable, 'scripts/repository_checks.py']
    inspected = subprocess.run(command, cwd=ROOT, env=command_env, capture_output=True)
    if inspected.returncode:
        raise SystemExit(inspected.stderr.decode('utf-8', errors='replace'))
    save_json(checks / 'results/checks.json', json.loads(inspected.stdout))
    save_json(checks / 'environment.json', env)
    check_code = code_snapshot(checks)
    save_json(checks / 'manifest.json', {'schema_version': 1, 'run_id': checks.name,
        'status': 'completed', 'kind': 'repository_check', 'created_utc': utc_now(),
        'code': check_code, 'environment': env,
        'randomness': {'seeds': [], 'deterministic': True, 'note': 'Fixed fixtures; no model training or random sampling.'},
        'data': [{'id': 'ata1101-fixture', 'version': check_code['commit'],
                  'embedding_sha256': sha256(ROOT / 'data/examples/ata1101_no_av_embs.npy'),
                  'segmentation_sha256': sha256(ROOT / 'data/examples/ata1101.seg_B2')}],
        'models': [], 'commands': ['PYTHONPATH=src python -m unittest discover -s tests -v',
                                  'PYTHONPATH=src python scripts/repository_checks.py'],
        'artifacts': artifact_inventory(checks),
        'reproducibility': {'level': 'rerun_complete', 'limitations': ['No encoder or classifier checkpoint inference.']}})
    audit_code = code_snapshot(audit)
    for source in sorted((audit / 'reproduce/audit').glob('*.py')):
        audit_code['source_files'][source.relative_to(audit).as_posix()] = sha256(source)
    audit_code['source_tree_sha256'] = hashlib.sha256(json.dumps(audit_code['source_files'], sort_keys=True).encode()).hexdigest()
    audit_code['note'] = 'Audit originally executed outside Git earlier on 2026-11-16; exact audit scripts archived here. Git commit describes integration base, not a nonexistent earlier audit commit.'
    original_env = {'python': '3.7.3', 'platform': 'Windows 10 x86_64', 'packages': {},
                    'note': 'Original audit used standard library only. Figure generation environment stored separately.'}
    save_json(audit / 'environment.json', original_env)
    summary = json.loads((audit / 'results/summary.json').read_text(encoding='utf-8'))
    save_json(audit / 'manifest.json', {'schema_version': 1, 'run_id': audit.name,
        'status': 'completed', 'kind': 'corpus_audit', 'created_utc': utc_now(),
        'code': audit_code, 'environment': original_env,
        'randomness': {'seeds': [], 'deterministic': True, 'note': 'Full archive traversal; no stochastic sampling. No model used.'},
        'data': [{'id': 'CORPRES-local-2026-11-16', 'version': 'split archive, five parts',
                  'location_env': 'CORPRES_PARTS_DIR', 'parts': summary['part_hashes']}],
        'models': [], 'commands': [
            '.\\reproduce\\reproduce.ps1 -OutputDirectory <fresh-audit-workdir> -PartsDirectory <archive-parts-directory> (run directory)',
            '.\\scripts\\research.ps1 figures (repository root, pinned figure environment)'],
        'artifacts': artifact_inventory(audit),
        'reproducibility': {'level': 'original_execution_with_archived_sources',
            'limitations': ['54-hour archive not reread during registration.', 'No expert acoustic boundary validation.',
                           'Large indexes and per-segment cache remain external and regenerable.']}})
    metrics = json.loads((legacy / 'results/metrics.json').read_text(encoding='utf-8'))
    hashes = {'reproduce/evaluate.py': sha256(legacy / 'reproduce/evaluate.py')}
    code = {'repository': 'https://github.com/Cogniscy/AWM_test', 'commit': check_code['commit'],
            'dirty': False, 'source_files': hashes,
            'source_tree_sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            'note': 'Unchanged imported historical evaluation script from the stated upstream commit.'}
    historical_env = {'python': '3.12 (patch version not recorded)', 'packages': {'numpy': metrics['numpy']},
                      'platform': 'Not recorded in the imported report.'}
    save_json(legacy / 'environment.json', historical_env)
    save_json(legacy / 'manifest.json', {'schema_version': 1, 'run_id': legacy.name,
        'status': 'imported', 'kind': 'model_evaluation', 'created_utc': utc_now(),
        'code': code, 'environment': historical_env,
        'randomness': {'seeds': [], 'deterministic': True, 'note': 'Historical fixed-input evaluation, dropout disabled.'},
        'data': [{'id': key, 'sha256': value, 'location': 'External original thesis dataset; see README.'}
                 for key, value in metrics['sha256'].items() if key.endswith('.pt')],
        'models': [{'id': name, 'revision': check_code['commit'],
                    'weights_sha256': metrics['sha256'][f'models/baseline/{name}_model.pth'],
                    'availability': 'external, absent from Git'} for name in ('VACXUXVEXO', 'RGCAIQYZHB')],
        'commands': ['python scripts/repository_checks.py (arithmetic check from saved matrices)',
                     'Historical full inference requires exact external inputs and path adaptation in reproduce/evaluate.py; see README.'],
        'artifacts': artifact_inventory(legacy),
        'reproducibility': {'level': 'imported_evidence_with_verified_matrix_arithmetic',
            'limitations': ['No new checkpoint inference.', 'Different class sets and selected frames.',
                           'Full original train/test split cannot be reconstructed from basenames.']}})
    print('Registered audit, repeated repository checks and imported classifier evidence.')


if __name__ == '__main__':
    main()
