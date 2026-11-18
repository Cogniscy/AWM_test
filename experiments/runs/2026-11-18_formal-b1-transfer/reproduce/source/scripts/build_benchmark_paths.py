"""Separate application holdout from unseen unordered compositions and order holdout."""
import collections
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT))
import transition_graph


def action(edge):return {key:edge[key] for key in ['feature','from','to']}


def composition_key(path):
    return json.dumps(sorted([action(e) for e in path],key=lambda a:json.dumps(a,sort_keys=True)),sort_keys=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_benchmark-path-design')
    args=parser.parse_args()
    graph=json.loads((ROOT/'configs/corpres_b1_graph_v1.json').read_text(encoding='utf-8'))
    held={split:{tuple(p) for p in pairs} for split,pairs in graph['application_holdout'].items()}
    groups=transition_graph.two_step_paths(graph['edges'])
    candidates=[]
    for (source,target),paths in sorted(groups.items()):
        if len(transition_graph.differences(graph['labels'],source,target))!=2:continue
        for path in paths:
            if path[0]['feature']==path[1]['feature']:continue
            candidates.append({'source':source,'target':target,'intermediate':path[0]['target'],
                'actions':[action(e) for e in path],'edges':[[e['source'],e['target']] for e in path],
                'composition':composition_key(path)})
    application={'train':[],'validation':[],'test':[]}
    for item in candidates:
        edges={tuple(p) for p in item['edges']}
        fold='test' if edges&held['test'] else 'validation' if edges&held['validation'] else 'train'
        application[fold].append(item)
    composition={'train':[],'validation':[],'test':[]}
    for item in application['train']:
        bucket=int(hashlib.sha256(item['composition'].encode()).hexdigest()[:8],16)%10
        composition['train' if bucket<6 else 'validation' if bucket<8 else 'test'].append(item)
    order={'train':[],'test':[]}
    pair_groups=collections.defaultdict(list)
    for item in application['train']:pair_groups[item['source'],item['target']].append(item)
    for pair,items in sorted(pair_groups.items()):
        items.sort(key=lambda r:json.dumps(r['actions'],sort_keys=True))
        order['train'].append(items[0]);order['test'].extend(items[1:])
    def codes(rows):return {json.dumps(a,sort_keys=True) for r in rows for a in r['actions']}
    promoted=[]
    while (codes(composition['test'])|codes(composition['validation']))-codes(composition['train']):
        missing=(codes(composition['test'])|codes(composition['validation']))-codes(composition['train'])
        remaining=composition['test']+composition['validation']
        keys=sorted({r['composition'] for r in remaining})
        chosen=max(keys,key=lambda key:(len(codes([r for r in remaining if r['composition']==key])&missing),key))
        promoted.append(chosen)
        for fold in ['validation','test']:
            composition['train'].extend(r for r in composition[fold] if r['composition']==chosen)
            composition[fold]=[r for r in composition[fold] if r['composition']!=chosen]
    checks={
        'no_heldout_application_inside_application_train':not any(tuple(e) in held['validation']|held['test'] for r in application['train'] for e in r['edges']),
        'composition_groups_disjoint':all(not ({r['composition'] for r in composition[a]}&{r['composition'] for r in composition[b]}) for a,b in itertools.combinations(composition,2)),
        'composition_test_action_codes_seen':codes(composition['test'])<=codes(composition['train']),
        'composition_validation_action_codes_seen':codes(composition['validation'])<=codes(composition['train']),
        'order_test_action_codes_seen':codes(order['test'])<=codes(order['train'])}
    if not all(checks.values()):raise ValueError('Invalid benchmark design: '+str(checks))
    result={'version':'minimal-compositions-v1','coverage_repair_promoted_groups':promoted,
        'feature_graph_sha256':sha256(ROOT/'configs/corpres_b1_graph_v1.json'),
        'application':application,'composition':composition,'order':order,'checks':checks,
        'semantics':'These are separate experiments, not a single train/test partition. Test paths never used for model selection.'}
    save_json(ROOT/'configs/corpres_b1_benchmark_paths_v1.json',result)
    run=args.run;run.mkdir(parents=True,exist_ok=False)
    save_json(run/'results/summary.json',{'counts':{name:{fold:len(rows) for fold,rows in exp.items()} for name,exp in [('application',application),('composition',composition),('order',order)]},'checks':checks})
    print(json.dumps(json.loads((run/'results/summary.json').read_text()),indent=2))


if __name__=='__main__':main()
