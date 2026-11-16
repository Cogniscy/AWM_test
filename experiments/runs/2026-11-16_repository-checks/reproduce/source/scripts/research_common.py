"""Small standard-library helpers for versioned research records."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def environment() -> dict:
    packages = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get('Name')
        if name:
            packages[name] = distribution.version
    return {'python': sys.version, 'platform': platform.platform(),
            'packages': dict(sorted(packages.items())), 'captured_utc': utc_now()}


def code_snapshot(run: Path) -> dict:
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    diff = subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT)
    candidates = []
    for directory in ('src', 'configs', 'scripts', 'tests', 'graph_editor'):
        candidates.extend((ROOT / directory).rglob('*'))
    candidates.extend(ROOT.glob('*.py'))
    candidates.extend(ROOT.glob('*.toml'))
    candidates.extend(ROOT.glob('requirements-research*'))
    hashes = {}
    for source in sorted(set(candidates)):
        if not source.is_file() or any(p in ('node_modules', '__pycache__', 'dist', 'build') for p in source.parts):
            continue
        if source.suffix not in ('.py', '.ps1', '.json', '.toml', '.jsx', '.css', '.txt', '.lock'):
            continue
        if source.stat().st_size > 2 * 1024 * 1024:
            continue
        destination = run / 'reproduce' / 'source' / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[destination.relative_to(run).as_posix()] = sha256(destination)
    patch = run / 'reproduce' / 'worktree.patch'
    patch.write_bytes(diff)
    return {'repository': 'https://github.com/Cogniscy/AWM_test', 'commit': commit,
            'dirty': bool(status), 'source_files': hashes,
            'source_tree_sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            'patch': patch.relative_to(run).as_posix(), 'patch_sha256': sha256(patch)}


def artifact_inventory(run: Path) -> list[dict]:
    records = []
    for path in sorted(run.rglob('*')):
        if not path.is_file() or path.name == 'manifest.json' or '__pycache__' in path.parts:
            continue
        relative = path.relative_to(run).as_posix()
        records.append({'path': relative, 'sha256': sha256(path), 'bytes': path.stat().st_size,
                        'kind': 'source' if relative.startswith('reproduce/') else path.suffix.lstrip('.') or 'text'})
    return records


def safe_member(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes record: {relative}')
    return path


def validate_record(run: Path) -> list[str]:
    errors = []
    try:
        value = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        required = ('schema_version', 'run_id', 'status', 'kind', 'created_utc', 'code',
                    'environment', 'randomness', 'data', 'models', 'commands', 'artifacts', 'reproducibility')
        for key in required:
            if key not in value:
                errors.append(f'{run.name}: missing {key}')
        if errors:
            return errors
        if value['status'] not in ('planned', 'completed', 'imported', 'failed'):
            errors.append(f'{run.name}: invalid status')
        code = value['code']
        if len(code.get('commit', '')) != 40:
            errors.append(f'{run.name}: full Git commit required')
        if code.get('dirty') and not code.get('source_files'):
            errors.append(f'{run.name}: dirty code requires source snapshot')
        for relative, expected in code.get('source_files', {}).items():
            path = safe_member(run, relative)
            if not path.is_file() or sha256(path) != expected:
                errors.append(f'{run.name}: source mismatch {relative}')
        if code.get('source_files'):
            tree = hashlib.sha256(json.dumps(code['source_files'], sort_keys=True).encode()).hexdigest()
            if tree != code.get('source_tree_sha256'):
                errors.append(f'{run.name}: source tree digest mismatch')
        if code.get('patch'):
            patch = safe_member(run, code['patch'])
            if not patch.is_file() or sha256(patch) != code.get('patch_sha256'):
                errors.append(f'{run.name}: patch digest mismatch')
        if value['status'] == 'completed' and value['kind'] in ('training', 'model_evaluation'):
            if not value['models']:
                errors.append(f'{run.name}: completed model run requires models')
            for model in value['models']:
                if not model.get('revision') or len(model.get('weights_sha256', '')) != 64:
                    errors.append(f'{run.name}: model revision and weight SHA256 required')
            if value['kind'] == 'training' and not value['randomness'].get('seeds'):
                errors.append(f'{run.name}: training seed required')
        if value['status'] in ('completed', 'imported') and not value['artifacts']:
            errors.append(f'{run.name}: result artifacts required')
        for artifact in value['artifacts']:
            path = safe_member(run, artifact['path'])
            if not path.is_file() or sha256(path) != artifact['sha256']:
                errors.append(f'{run.name}: artifact mismatch {artifact["path"]}')
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(f'{run.name}: {error}')
    return errors
