"""Validate retained records, source archives, vector pairs and PDF freshness."""
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

from build_paper import freshness_errors
from research_common import ROOT, safe_member, sha256, validate_record


def main():
    errors = []
    schema = json.loads((ROOT / 'experiments/manifest.schema.json').read_text(encoding='utf-8'))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for area in ('runs', 'imported'):
        for manifest in sorted((ROOT / 'experiments' / area).glob('*/manifest.json')):
            for error in validator.iter_errors(json.loads(manifest.read_text(encoding='utf-8'))):
                errors.append(f'{manifest.parent.name}: schema: {error.message}')
            errors.extend(validate_record(manifest.parent))
            print('Record:', manifest.parent.name)
    sources = ROOT / 'paper/sources'
    bibliography = (ROOT / 'paper/references.bib').read_text(encoding='utf-8')
    for record in json.loads((sources / 'manifest.json').read_text(encoding='utf-8'))['sources']:
        path = safe_member(sources, record['file'])
        if not path.is_file() or sha256(path) != record['sha256']:
            errors.append('Source archive mismatch: ' + record['file'])
        if not safe_member(sources, record['analysis']).is_file():
            errors.append('Missing source analysis: ' + record['analysis'])
        if not re.search(r'@\w+\s*\{\s*' + re.escape(record['citation_key']) + r'\s*,', bibliography):
            errors.append('Missing BibTeX entry: ' + record['citation_key'])
    for figures in [ROOT / 'paper/figures', *(ROOT / 'experiments').glob('runs/*/figures')]:
        for svg in figures.glob('*.svg'):
            if not svg.with_suffix('.pdf').is_file():
                errors.append('Missing vector PDF: ' + str(svg))
        for pdf in figures.glob('*.pdf'):
            if not pdf.with_suffix('.svg').is_file():
                errors.append('Missing vector SVG: ' + str(pdf))
    errors.extend(freshness_errors())
    if errors:
        raise SystemExit('\n'.join(errors))
    print('Research records, source hashes, vector figures and current PDF are valid.')


if __name__ == '__main__':
    main()
