"""Fit atomic operators using composite endpoints only; evaluate hidden atoms and ABC.

Development pilot with four independent validation bases; no C1-C4 acceptance test.
"""
import itertools
import argparse
import json
import sys
import csv
from pathlib import Path
import numpy as np
import torch
from research_common import ROOT,save_json,sha256,environment,code_snapshot
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.compositional import SharedPredictor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_controlled-vtl-training-v2')
    parser.add_argument('--data',type=Path,default=ROOT/'local-data/controlled-vtl-pilot')
    parser.add_argument('--model-directory',type=Path,default=ROOT/'local-data/controlled-vtl-models-v2')
    args=parser.parse_args();data=args.data
    if not (data/'embeddings.npz').is_file() or not (data/'index.json').is_file():
        raise ValueError('Wait for completed synthesis/encoding before training; no run created.')
    verification=json.loads((data/'verification.json').read_text(encoding='utf-8'))
    if not verification['complete'] or verification['mismatches']:
        raise ValueError('Verify coupled-noise dataset before training')
    run=args.run;run.mkdir(parents=True,exist_ok=False)
    output=args.model_directory;output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cfg={'role':'H4-P engineering pilot; not confirmatory','widths':[16,64],'seeds':[17,42,2026],
        'conditions':['no_action','fixed_path','variable_paths','action_only'],'steps':1000,'lr':.001,
        'depth':1,'loss':'composite endpoint MSE only','train_bases':12,'validation_bases':4,
        'train_sets':[[0,1],[0,2],[1,2]],'heldout_atomic_sets':[[0],[1],[2]],'heldout_composition':[0,1,2],
        'no_early_stopping_or_final_test':True,'embedding_sha256':sha256(data/'embeddings.npz')}
    save_json(run/'config.json',cfg);save_json(run/'environment.json',environment())
    save_json(run/'execution_code.json',code_snapshot(run))
    archive=np.load(data/'embeddings.npz',allow_pickle=False)
    records=json.loads((data/'index.json').read_text());by_id={r['id']:r for r in records}
    def tag(base,seed,actions):
        bits=[int(a in actions) for a in range(3)]
        return f'b{base:02d}-s{seed}-'+''.join(map(str,bits))
    sources=[];targets=[];actions=[];source_ids=[];target_ids=[]
    for base in range(12):
        for seed in [17,42]:
            for sequence in cfg['train_sets']:
                initial=tag(base,seed,[]);final=tag(base,seed,sequence)
                sources.append(archive[initial]);targets.append(archive[final]);actions.append(sequence)
                source_ids.append(initial);target_ids.append(final)
    assert all(sum(by_id[name]['bits'])==2 for name in target_ids)
    assert not any(by_id[name]['base_id']>=12 for name in source_ids+target_ids)
    save_json(run/'training_access.json',{'source_ids':sorted(set(source_ids)),'target_ids':sorted(set(target_ids)),
        'atomic_or_intermediate_targets_accessed_for_fitting_T':False})
    x=torch.tensor(np.stack(sources));y=torch.tensor(np.stack(targets));a=torch.tensor(actions)
    design=np.zeros((len(actions),3))
    for i,sequence in enumerate(actions):design[i,sequence]=1
    shifts=np.linalg.lstsq(design,y.numpy()-x.numpy(),rcond=None)[0]
    validation=[]
    for base in range(12,16):
        for sequence in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
            kind='atomic' if len(sequence)==1 else 'known_set_new_base' if len(sequence)==2 else 'unseen_ABC'
            for order in itertools.permutations(sequence):
                validation.append({'base':base,'kind':kind,'actions':list(order),
                    'source':tag(base,2026,[]),'target':tag(base,2026,sequence)})
    # Evaluate by length; true intermediates never feed the rollout.
    def evaluate(predictor,model,width,seed):
        rows=[]
        for item in validation:
            initial=torch.tensor(archive[item['source']])[None,:]
            codes=torch.tensor([item['actions']])
            with torch.no_grad():predicted=predictor(initial,codes)[0].numpy()
            target=archive[item['target']]
            rows.append({'model':model,'width':width,'seed':seed,'base':item['base'],'kind':item['kind'],
                'actions':','.join(map(str,item['actions'])),'mse':float(np.mean((predicted-target)**2)),
                'norm_deviation':float(abs(np.linalg.norm(predicted)-1.))})
        return rows
    metrics=evaluate(lambda x,a:x,'identity',0,0)
    metrics+=evaluate(lambda x,a:x+torch.tensor(shifts[a.numpy()].sum(axis=1),dtype=torch.float32),'shared_action_shift',0,0)
    curve=[];models=[]
    for condition in cfg['conditions']:
        for width in cfg['widths']:
            for seed in cfg['seeds']:
                torch.manual_seed(seed);rng=np.random.default_rng(seed)
                model=SharedPredictor(256,3,width=width,depth=1,conditional=condition!='no_action')
                optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
                for step in range(cfg['steps']):
                    codes=a.clone()
                    if condition=='variable_paths':
                        flip=rng.random(len(codes))<.5;codes[flip]=codes[flip][:,[1,0]]
                    initial=torch.zeros_like(x) if condition=='action_only' else x
                    predicted=model(initial,codes);loss=((predicted-y)**2).mean()
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                    if step%100==0:curve.append({'condition':condition,'width':width,'seed':seed,'step':step,'train_mse':float(loss.detach())})
                model.eval()
                predictor=(lambda z,c:model(torch.zeros_like(z),c)) if condition=='action_only' else model
                metrics+=evaluate(predictor,condition,width,seed)
                path=output/f'{condition}-{width}-{seed}.pt';torch.save(model.state_dict(),path)
                models.append({'id':path.stem,'weights_sha256':sha256(path),'parameters':sum(p.numel() for p in model.parameters())})
                print(condition,width,seed,'train',float(loss.detach()),flush=True)
    (run/'tables').mkdir(exist_ok=True)
    for name,rows in [('metrics',metrics),('learning_curves',curve)]:
        with (run/f'tables/{name}.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_json(run/'results/summary.json',{'fits':len(models),'validation_base_count':4,
        'train_endpoint_pairs':len(sources),'atomic_targets_used_for_T_training':False,'final_test_evaluated':False,
        'scope':'Latent endpoint and atomic recovery pilot only; no validated independent acoustic readout or preregistered C1-C4 decision.'})
    save_json(run/'models_manifest.json',models)


if __name__=='__main__':main()
