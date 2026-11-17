"""Create a planned experiment with immutable source snapshot and environment."""
import argparse
import json
from pathlib import Path

from research_common import ROOT, artifact_inventory, code_snapshot, environment, save_json, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id', help='For example 2026-11-20_devoice-seed17')
    parser.add_argument('--kind', choices=('training', 'model_evaluation', 'corpus_audit', 'repository_check'), default='training')
    parser.add_argument('--seed', type=int, action='append', default=[])
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run_id must be one directory name')
    if args.kind == 'training' and not args.seed:
        parser.error('training requires at least one --seed')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    run = ROOT / 'experiments' / 'runs' / args.run_id
    run.mkdir(parents=True, exist_ok=False)
    save_json(run / 'config.json', config)
    env = environment()
    save_json(run / 'environment.json', env)
    code = code_snapshot(run)
    (run / 'README.md').write_text('# ' + args.run_id + '\n\nСтатус: planned. Результаты ещё не получены.\n\n'
        'Перед выполнением заполнить команды, версии данных, моделей, разбиение и критерий выбора. '
        'После выполнения сохранить текст, таблицы, SVG/PDF, обновить artifacts и status в manifest.json.\n', encoding='utf-8')
    save_json(run / 'manifest.json', {'schema_version': 1, 'run_id': args.run_id, 'status': 'planned',
        'kind': args.kind, 'created_utc': utc_now(), 'code': code, 'environment': env,
        'randomness': {'seeds': args.seed, 'deterministic': None, 'note': 'Pending execution.'},
        'data': config.get('data', []), 'models': config.get('models', []), 'commands': [],
        'protocol': config, 'artifacts': artifact_inventory(run),
        'reproducibility': {'level': 'planned', 'limitations': ['No execution yet.']}})
    print(run)


if __name__ == '__main__':
    main()
