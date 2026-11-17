"""Engineering pilot on provisional graph and train-speaker development utterances.

Not the confirmatory benchmark: graph/IPA and text-family splits remain unreviewed.
"""
import csv
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from research_common import ROOT,save_json,sha256,environment
sys.path.insert(0,str(ROOT))
import transition_graph


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'local-data/b1-pilot')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_predictor-development-pilot')
    args=parser.parse_args()
    torch.set_num_threads(4)
    data=args.data
    run=args.run
    run.mkdir(parents=True,exist_ok=False)
    rows=json.loads((data/'segments.json').read_text())
    stems=sorted({r['stem'] for r in rows});random.Random(17).shuffle(stems)
    val=set(stems[:20]);train=set(stems[20:])
    save_json(run/'split.json',{'train':sorted(train),'development_validation':sorted(val),
        'limitations':'Utterance split only; shared text families not audited. No final-test data.'})
    graph=transition_graph.initial_graph(ROOT/'configs')
    labels=graph['labels']
    matrices={stem:np.load(data/'embeddings'/Path(stem+'.npz'))['means'] for stem in stems}
    def prototypes(subset):
        grouped={}
        for row in rows:
            if row['stem'] in subset and row['row'] is not None and row['label'] in labels:
                vector=matrices[row['stem']][row['row']]
                vector=vector/max(np.linalg.norm(vector),1e-12)
                grouped.setdefault(row['label'],[]).append(vector)
        return {label:np.mean(values,axis=0) for label,values in grouped.items()}
    train_proto=prototypes(train);val_proto=prototypes(val)
    shared=set(train_proto)&set(val_proto)
    paths=[]
    for (source,target),options in transition_graph.two_step_paths(graph['edges']).items():
        if source in shared and target in shared:
            for first,second in options:
                paths.append((source,target,[first,second]))
    if not paths:raise ValueError('No supported paths')
    def action(edge):
        diff=transition_graph.differences(labels,edge['source'],edge['target'])
        return json.dumps(diff,sort_keys=True)
    actions=sorted({action(edge) for _,_,path in paths for edge in path})
    codes={a:i for i,a in enumerate(actions)}
    fixed={}
    for path in paths:fixed.setdefault(path[:2],path)
    cfg={'status':'engineering_pilot','widths':[16,64],'seeds':[17,42,2026],
        'conditions':['no_action','fixed_path','variable_paths'],'steps':200,'optimizer':'Adam',
        'lr':.003,'loss':'terminal_mean_squared_error','graph_status':'legacy_provisional_not_IPA_validated',
        'segment_index_sha256':sha256(data/'segments.json'),'supported_labels':sorted(shared),
        'paths':len(paths),'endpoint_pairs':len(fixed),'actions':len(actions),
        'selection':'final update; no test-based or validation-based early stopping',
        'path_budget':'one route per endpoint pair per update in every condition; variable routes sampled per pair'}
    save_json(run/'config.json',cfg);save_json(run/'environment.json',environment())
    by_pair={pair:[p for p in paths if p[:2]==pair] for pair in fixed}
    def tensors(selected,protos):
        x=torch.tensor(np.stack([protos[s] for s,t,p in selected]),dtype=torch.float32)
        y=torch.tensor(np.stack([protos[t] for s,t,p in selected]),dtype=torch.float32)
        a=torch.tensor([[codes[action(e)] for e in p] for s,t,p in selected])
        return x,y,a
    class Predictor(nn.Module):
        def __init__(self,width,conditional):
            super().__init__();self.conditional=conditional
            self.net=nn.Sequential(nn.Linear(256+(len(actions) if conditional else 0),width),nn.GELU(),nn.Linear(width,256))
        def forward(self,x,a):
            for step in range(a.shape[1]):
                z=torch.cat([x,torch.nn.functional.one_hot(a[:,step],len(actions)).float()],dim=1) if self.conditional else x
                x=x+self.net(z)
            return x
    outcomes=[];curves=[]
    xval,yval,aval=tensors(paths,val_proto)
    identity=float(((xval-yval)**2).mean())
    symbolic=float(np.mean([(train_proto[t]-val_proto[t])**2 for s,t,p in paths]))
    for condition in cfg['conditions']:
        for width in cfg['widths']:
            for seed in cfg['seeds']:
                torch.manual_seed(seed);rng=random.Random(seed)
                model=Predictor(width,condition!='no_action');optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
                for step in range(cfg['steps']):
                    selected=[rng.choice(by_pair[pair]) if condition=='variable_paths' else fixed[pair] for pair in sorted(fixed)]
                    x,y,a=tensors(selected,train_proto)
                    loss=((model(x,a)-y)**2).mean();optimizer.zero_grad();loss.backward();optimizer.step()
                    if step%20==0:curves.append({'condition':condition,'width':width,'seed':seed,'step':step,'train_mse':float(loss.detach())})
                with torch.no_grad():error=float(((model(xval,aval)-yval)**2).mean())
                weights=data/'predictor-checkpoints'/f'{condition}-{width}-{seed}.pt';weights.parent.mkdir(exist_ok=True)
                torch.save(model.state_dict(),weights)
                outcomes.append({'condition':condition,'width':width,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),
                    'train_mse_last_preupdate':float(loss.detach()),'development_mse_all_paths':error,
                    'identity_mse':identity,'symbolic_oracle_train_prototype_mse':symbolic,'weights_sha256':sha256(weights)})
    for name,records in [('metrics',outcomes),('learning_curves',curves)]:
        (run/'tables').mkdir(exist_ok=True)
        with (run/f'tables/{name}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    save_json(run/'results/summary.json',{'config':cfg,'results':outcomes,
        'interpretation':'Development engineering diagnostic only; not action/composition holdout, causal evidence or minimal-capacity claim.'})
    print('Completed',len(outcomes),'development fits;',len(paths),'paths;',len(shared),'labels')


if __name__=='__main__':main()
