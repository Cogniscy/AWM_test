"""Build a versioned broad feature subset; exclude unresolved and reduced vowels."""
import csv
import argparse
import itertools
import json
import sys
from pathlib import Path
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT))
import transition_graph


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_feature-graph-audit')
    args=parser.parse_args()
    directory=args.run
    directory.mkdir(parents=True,exist_ok=False)
    original=json.loads((ROOT/'configs/corpres_features.json').read_text(encoding='utf-8'))['labels']
    mappings=list(csv.DictReader((ROOT/'experiments/runs/2026-11-16_corpus-audit/tables/ipa_mapping.csv').open(encoding='utf-8-sig')))
    mapping={row['raw_label']:row for row in mappings}
    labels={}
    for label,item in original.items():
        features=dict(item['features'])
        if features['type']=='vowel':
            if not label.endswith('0'):continue
            features.pop('vowel_variant',None)
        else:
            features['secondary_palatalization']=features.pop('palatalized')
            features['length']='short'
        labels[label]={'ipa':item['ipa'],'features':features,'mapping':'broad category, not narrow articulatory measurement'}
    for label,base in [("g'",'g'),("h'",'h')]:
        features=dict(labels[base]['features']);features['secondary_palatalization']=True
        labels[label]={'ipa':mapping[label]['broad_ipa'],'features':features,'mapping':'broad_correspondence'}
    labels['sc']={'ipa':mapping['sc']['broad_ipa'],'features':{'type':'consonant','voice':'voiceless',
        'place':'alveolo-palatal','manner':'fricative','secondary_palatalization':False,'length':'long'},
        'mapping':'broad_correspondence; primary alveolo-palatal place, not secondary palatalization'}
    config={'version':'corpres-b1-broad-features-v1','status':'explicit conservative research coding; not expert narrow transcription',
        'sources':['https://www.coli.uni-saarland.de/elaut/Languages_Sites/sampaRussisch.htm',
            'https://www.internationalphoneticassociation.org/content/full-ipa-chart'],
        'legacy_features_sha256':sha256(ROOT/'configs/corpres_features.json'),
        'exclusions':{'reduced_vowels':'Unresolved realization versus phonemic feature conflict; no a4=schwa/open contradiction propagated',
            'rare_labels':'H,C,CH,SC,ch_,zh-prime and annotation events excluded pending codebook/expert review'},
        'semantics':['Broad categorical features, not independent physical controls.',
            'secondary_palatalization is not inherent softness; ch/sc have primary alveolo-palatal place.',
            'Place distinctions are coarse research categories; detailed dentalization/velarization unmodeled.',
            'Vowels limited to stressed inventory; stress fixed, no vowel_variant operation.'],
        'labels':labels}
    save_json(ROOT/'configs/corpres_b1_features_v1.json',config)
    edges=[]
    for a,b in itertools.permutations(sorted(labels),2):
        try:edges.append(transition_graph.transition(labels,a,b))
        except ValueError:pass
    def action(e):return json.dumps({k:e[k] for k in ['feature','from','to']},sort_keys=True)
    validation={tuple(p) for p in [("b'","p'"),("p'","b'")]}
    test={tuple(p) for p in [('d','t'),('t','d')]}
    train=[e for e in edges if (e['source'],e['target']) not in validation|test]
    all_paths=transition_graph.two_step_paths(edges)
    train_paths=transition_graph.two_step_paths(train)
    minimal={pair:[path for path in paths if len(transition_graph.differences(labels,*pair))==2
             and path[0]['feature']!=path[1]['feature']] for pair,paths in all_paths.items()}
    minimal={pair:paths for pair,paths in minimal.items() if paths}
    known={action(e) for e in train}
    assert all(action(e) in known for e in edges if (e['source'],e['target']) in validation|test)
    assert all((e['source'],e['target']) not in validation|test for paths in train_paths.values() for p in paths for e in p)
    save_json(ROOT/'configs/corpres_b1_graph_v1.json',{'version':config['version'],'labels':labels,'edges':edges,
        'application_holdout':{'validation':[list(p) for p in sorted(validation)],'test':[list(p) for p in sorted(test)]},
        'train_edges':train,'conditioning':'feature/from/to only; target class forbidden'})
    report={'labels':len(labels),'edges':len(edges),'action_codes':len({action(e) for e in edges}),
        'two_step_paths':sum(len(v) for v in all_paths.values()),'endpoint_pairs':len(all_paths),
        'minimal_two_feature_paths':sum(len(v) for v in minimal.values()),
        'minimal_endpoint_pairs':len(minimal),'minimal_pairs_with_multiple_orders':sum(len(v)>1 for v in minimal.values()),
        'train_edges':len(train),'train_two_step_paths':sum(len(v) for v in train_paths.values()),
        'heldout_applications_removed_from_all_training_paths':True,'heldout_action_codes_seen_in_train':True,
        'excluded_raw_labels':[row['raw_label'] for row in mappings if row['raw_label'] not in labels],
        'scope':'Broad feature graph and mechanical holdout audit; no articulatory intervention validation.'}
    save_json(directory/'results/summary.json',report)
    save_json(directory/'features.json',config)
    with (directory/'edges.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['source','target','feature','from','to','enabled','split']);writer.writeheader()
        for edge in edges:writer.writerow({**edge,'split':'validation' if (edge['source'],edge['target']) in validation else 'test' if (edge['source'],edge['target']) in test else 'train'})
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
