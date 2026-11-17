"""Register one completed stage with retained source snapshot and artifact hashes."""
import argparse
import json
from pathlib import Path
from research_common import ROOT,save_json,sha256,environment,code_snapshot,artifact_inventory,utc_now


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--kind',required=True)
    parser.add_argument('--status',choices=['completed','failed','planned'],default='completed')
    parser.add_argument('--commands-file',type=Path,required=True)
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--resnapshot-code',action='store_true',help='Replace retained executed-code provenance deliberately; ordinary refresh preserves it')
    parser.add_argument('--models-file',type=Path)
    parser.add_argument('--seeds',type=int,nargs='*')
    parser.add_argument('--data-file',type=Path)
    args=parser.parse_args();run=args.run.resolve()
    previous=json.loads((run/'manifest.json').read_text(encoding='utf-8')) if (run/'manifest.json').exists() else None
    if previous and not args.refresh:raise ValueError('Already registered; deliberate --refresh required')
    if not (run/'README.md').is_file():raise ValueError('Write the stage report before registering')
    env=json.loads((run/'environment.json').read_text(encoding='utf-8')) if (run/'environment.json').is_file() else environment()
    save_json(run/'environment.json',env)
    commands=args.commands_file.read_text(encoding='utf-8-sig').splitlines()
    if not any(commands):raise ValueError('Exact reproduction commands required')
    checkpoint=ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'
    models=previous['models'] if previous else []
    if args.kind in ('embedding_extraction','extraction_qa'):
        models=[{'id':'bshall-hubert-soft-v0.1','revision':'upstream release v0.1; retained implementation',
            'weights_sha256':sha256(checkpoint),'source':'https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt'}]
    execution=run/'execution_code.json'
    if previous and not args.resnapshot_code:code=previous['code']
    elif execution.exists() and not args.resnapshot_code:code=json.loads(execution.read_text(encoding='utf-8'))
    else:code=code_snapshot(run)
    if args.models_file:
        models=json.loads(args.models_file.read_text(encoding='utf-8'))
        for model in models:model.setdefault('revision',code['commit']+' + retained source snapshot')
    seeds=args.seeds if args.seeds is not None else previous['randomness']['seeds'] if previous else [17] if models else []
    if args.kind=='training' and (not models or not seeds):raise ValueError('Training requires explicit models and seeds')
    data=json.loads(args.data_file.read_text(encoding='utf-8')) if args.data_file else previous['data'] if previous else [{'id':'CORPRES-local-2026-11-16','archive_manifest':'experiments/runs/2026-11-16_corpus-audit/results/summary.json'}]
    randomness=previous['randomness'].copy() if previous else {'deterministic':False if models else True,
        'note':'Fixed extraction seed; GPU bit identity not guaranteed.' if models else 'Deterministic audit; no training.'}
    randomness['seeds']=seeds
    if args.kind=='training':
        randomness.update(deterministic=False,note='Training seeds fixed; see config for evaluator and sampling seeds. GPU bit identity is not guaranteed.')
    save_json(run/'manifest.json',{'schema_version':1,'run_id':run.name,'created_utc':utc_now(),'kind':args.kind,
        'status':args.status,'code':code,'environment':env,'models':models,
        'randomness':randomness,
        'data':data,
        'commands':commands,'artifacts':artifact_inventory(run),
        'reproducibility':{'level':'completed_stage_with_sources_and_exact_commands',
            'limitations':['Read README for scope, exclusions and observational interpretation.','Large cache remains external with checksums.']}})
    print('Registered',run.name)


if __name__=='__main__':main()
