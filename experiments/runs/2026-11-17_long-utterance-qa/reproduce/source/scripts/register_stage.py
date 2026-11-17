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
    args=parser.parse_args();run=args.run.resolve()
    if (run/'manifest.json').exists() and not args.refresh:raise ValueError('Already registered; deliberate --refresh required')
    if not (run/'README.md').is_file():raise ValueError('Write the stage report before registering')
    env=json.loads((run/'environment.json').read_text(encoding='utf-8')) if (run/'environment.json').is_file() else environment()
    save_json(run/'environment.json',env)
    commands=args.commands_file.read_text(encoding='utf-8-sig').splitlines()
    if not any(commands):raise ValueError('Exact reproduction commands required')
    checkpoint=ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'
    models=[]
    if args.kind in ('embedding_extraction','extraction_qa'):
        models=[{'id':'bshall-hubert-soft-v0.1','revision':'upstream release v0.1; retained implementation',
            'weights_sha256':sha256(checkpoint),'source':'https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt'}]
    save_json(run/'manifest.json',{'schema_version':1,'run_id':run.name,'created_utc':utc_now(),'kind':args.kind,
        'status':args.status,'code':code_snapshot(run),'environment':env,'models':models,
        'randomness':{'seeds':[17] if models else [],'deterministic':False if models else True,
            'note':'Fixed extraction seed; GPU bit identity not guaranteed.' if models else 'Deterministic audit; no training.'},
        'data':[{'id':'CORPRES-local-2026-11-16','archive_manifest':'experiments/runs/2026-11-16_corpus-audit/results/summary.json'}],
        'commands':commands,'artifacts':artifact_inventory(run),
        'reproducibility':{'level':'completed_stage_with_sources_and_exact_commands',
            'limitations':['Read README for scope, exclusions and observational interpretation.','Large cache remains external with checksums.']}})
    print('Registered',run.name)


if __name__=='__main__':main()
