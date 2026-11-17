"""Choose balanced train and disjoint-speaker/text validation pilot before new fits."""
import collections
import argparse
from pathlib import Path
import csv
import random
from research_common import ROOT,save_json,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_strict-pilot-design')
    args=parser.parse_args();run=args.run;run.mkdir(parents=True,exist_ok=False)
    path=ROOT/'experiments/runs/2026-11-17_b1-design-audit/tables/inventory.csv'
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    rng=random.Random(17);selected=[]
    for speaker in ['Alexander','Galina','Maria','Petr','Vladimir','Mikhail']:
        candidates=[r for r in rows if not r['structural_exclusion'] and r['speaker']==speaker
            and r['family_split']==('validation' if speaker=='Mikhail' else 'train')]
        selected.extend(rng.sample(candidates,100))
    train={r['family'] for r in selected if r['speaker']!='Mikhail'}
    val={r['family'] for r in selected if r['speaker']=='Mikhail'}
    assert not train&val
    save_json(run/'selection.json',{'selection':[{k:r[k] if k!='duration' else float(r[k]) for k in ['stem','speaker','duration']} for r in selected],
        'role':'500 train + 100 development validation; no final test'})
    with (run/'inventory.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    save_json(run/'results/summary.json',{'utterances':len(selected),'train':500,'validation':100,
        'train_val_family_overlap':0,'train_val_speaker_overlap':0,'seed':17,'final_test_records':0,
        'source_inventory_sha256':sha256(path),'speakers':dict(collections.Counter(r['speaker'] for r in selected))})
    print('Selected 500 training and 100 validation utterances; no final test.')


if __name__=='__main__':main()
