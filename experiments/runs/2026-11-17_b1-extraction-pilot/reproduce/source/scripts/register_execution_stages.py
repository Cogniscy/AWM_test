"""Register actual pilot runs, including the failed attempt; never invent results."""
import argparse
import json
import shutil
from research_common import ROOT,sha256,save_json,code_snapshot,artifact_inventory,utc_now


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    names=['encoder-preflight','b1-extraction-pilot','b1-extraction-pilot-v2','predictor-development-pilot']
    for suffix in names:
        run=ROOT/'experiments/runs'/('2026-11-17_'+suffix)
        if (run/'manifest.json').exists() and not args.refresh:raise ValueError('Already registered')
        training=suffix.startswith('predictor');failed=suffix=='b1-extraction-pilot'
        code=code_snapshot(run)
        if failed:code['note']='Corrected source snapshot; exact failing revision not archived. Failure line documented in README.'
        env=json.loads((run/'environment.json').read_text())
        models=[{'id':'hubert-soft-v0.1','revision':'bshall release/v0.1 + retained implementation',
            'weights_sha256':sha256(ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'),
            'source':'https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt'}]
        if training:
            for row in json.loads((run/'results/summary.json').read_text())['results']:
                models.append({'id':f"{row['condition']}-{row['width']}-{row['seed']}",'revision':code['commit']+'+snapshot',
                    'weights_sha256':row['weights_sha256'],'external_directory':'local-data/b1-pilot/predictor-checkpoints'})
        if suffix.endswith('pilot-v2'):
            for filename in ['selection.json','prepared.json']:
                shutil.copy2(ROOT/'local-data/b1-pilot'/filename,run/filename)
        save_json(run/'manifest.json',{'schema_version':1,'run_id':run.name,'created_utc':utc_now(),
            'status':'failed' if failed else 'completed','kind':'training' if training else 'embedding_extraction' if 'extraction' in suffix else 'encoder_preflight',
            'code':code,'environment':env,'randomness':{'seeds':[17,42,2026] if training else [17],
                'deterministic':False,'note':'Fixed selection/initialization seeds; numerical bit identity not guaranteed.'},
            'models':models,'data':[{'id':'CORPRES-B1-development','version':'2026-11-17',
                'selection_sha256':sha256(ROOT/'local-data/b1-pilot/selection.json')}],
            'commands':['See README.md for environment setup and preparation/execution commands.'],
            'artifacts':artifact_inventory(run),'reproducibility':{'level':'actual_execution_with_external_hashes',
                'limitations':['No confirmatory final test or H4; see README.', 'Audio, embeddings and weights external.']}})
    print('Registered four stage records.')


if __name__=='__main__':main()
