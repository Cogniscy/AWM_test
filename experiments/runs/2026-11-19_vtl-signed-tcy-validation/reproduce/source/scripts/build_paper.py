"""Build the XeLaTeX manuscript, or verify that current.pdf matches its sources."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from research_common import ROOT, save_json, sha256, utc_now

PAPER = ROOT / 'paper'


def source_hashes(paper: Path = PAPER) -> dict:
    sources = []
    for path in paper.rglob('*'):
        if not path.is_file() or 'build' in path.relative_to(paper).parts:
            continue
        if path.suffix in ('.tex', '.bib', '.sty', '.cls') or (path.parent.name == 'figures' and path.suffix in ('.svg', '.pdf')):
            sources.append(path)
    return {path.relative_to(paper).as_posix(): sha256(path) for path in sorted(sources)}


def freshness_errors(paper: Path = PAPER) -> list[str]:
    try:
        value = json.loads((paper / 'build_manifest.json').read_text(encoding='utf-8'))
        errors = []
        if source_hashes(paper) != value['sources']:
            errors.append('Manuscript sources changed; rebuild current.pdf.')
        if not (paper / 'current.pdf').is_file() or sha256(paper / 'current.pdf') != value['pdf_sha256']:
            errors.append('current.pdf missing or modified.')
        return errors
    except (OSError, ValueError, KeyError) as error:
        return [f'No valid paper build: {error}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        errors = freshness_errors()
        if errors:
            raise SystemExit('\n'.join(errors))
        print('current.pdf matches all manuscript sources.')
        return
    for executable in ('xelatex', 'bibtex'):
        if not shutil.which(executable):
            raise SystemExit(f'{executable} is required; install MiKTeX or TeX Live.')
    (PAPER / 'build').mkdir(exist_ok=True)
    latex = ['xelatex', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-output-directory=build', 'main.tex']
    logs = []
    for command in (latex, ['bibtex', 'build/main'], latex, latex):
        result = subprocess.run(command, cwd=PAPER, capture_output=True, timeout=180)
        logs.append(result.stdout + result.stderr)
        (PAPER / 'build' / 'build.log').write_bytes(b'\n'.join(logs))
        if result.returncode:
            print(result.stdout.decode('utf-8', errors='replace')[-7000:])
            print(result.stderr.decode('utf-8', errors='replace')[-2000:])
            raise SystemExit(f'Build failed; inspect {PAPER / "build/build.log"}')
    combined = logs[-1].decode('utf-8', errors='replace')
    if 'There were undefined references' in combined or 'Citation' in combined and 'undefined' in combined:
        raise SystemExit('Unresolved citations/references; inspect build/build.log.')
    destination = PAPER / 'current.pdf'
    shutil.copy2(PAPER / 'build/main.pdf', destination)
    tools = {}
    for command in ('xelatex', 'bibtex'):
        result = subprocess.run([command, '--version'], capture_output=True, text=True, errors='replace')
        tools[command] = result.stdout.splitlines()[0]
    save_json(PAPER / 'build_manifest.json', {'schema_version': 1, 'built_utc': utc_now(),
        'sources': source_hashes(), 'pdf': 'current.pdf', 'pdf_sha256': sha256(destination),
        'tools': tools, 'commands': [' '.join(x) for x in (latex, ['bibtex', 'build/main'], latex, latex)]})
    print(f'Built {destination} ({destination.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
