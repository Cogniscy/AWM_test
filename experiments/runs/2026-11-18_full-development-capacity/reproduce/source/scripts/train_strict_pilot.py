"""Individual-segment development benchmark; heldout applications/compositions on validation only."""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from research_common import ROOT,save_json,sha256,environment,code_snapshot
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.compositional import SharedPredictor,PhonemeReadout
from phoneme_embeddings.feature_actions import apply_feature_action


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays',type=Path,default=ROOT/'local-data/b1-strict-arrays')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_strict-predictor-pilot')
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--widths',type=int,nargs='+',default=[16,64])
    parser.add_argument('--seeds',type=int,nargs='+',default=[17,42,2026])
    parser.add_argument('--conditions',nargs='+',choices=['no_action','fixed_path','variable_paths','action_only'],default=['no_action','fixed_path','variable_paths','action_only'])
    parser.add_argument('--pairing',choices=['within_utterance','disjoint_utterance'],default='within_utterance')
    parser.add_argument('--model-directory',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--depth',type=int,default=1)
    parser.add_argument('--pairs-per-endpoint',type=int,default=20)
    parser.add_argument('--readout-steps',type=int,default=600)
    args=parser.parse_args();args.run.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    output=args.model_directory or args.arrays/'models';output.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(17)
    index=json.loads((args.arrays/'index.json').read_text(encoding='utf-8'))
    labels=index['labels'];label_id={label:i for i,label in enumerate(labels)}
    folds={fold:{name:np.load(args.arrays/fold/(name+'.npy')) for name in ['x','label','speaker','utterance']}
           for fold in ['train','validation']}
    graph=json.loads((ROOT/'configs/corpres_b1_graph_v1.json').read_text(encoding='utf-8'))
    design=json.loads((ROOT/'configs/corpres_b1_benchmark_paths_v1.json').read_text(encoding='utf-8'))
    actions=sorted({json.dumps(a,sort_keys=True) for experiment in ['application','composition']
        for paths in design[experiment].values() for path in paths for a in path['actions']})
    action_id={a:i for i,a in enumerate(actions)}
    cfg={'role':'development pilot, no final test','steps':args.steps,'batch_size':256,'lr':.001,
        'seeds':args.seeds,'widths':args.widths,'depth':args.depth,'conditions':args.conditions,
        'experiments':['application','composition'],'loss':'terminal MSE','pairing':args.pairing,
        'model_directory':str(output.resolve()),
        'array_index_sha256':sha256(args.arrays/'index.json'),'path_design_sha256':sha256(ROOT/'configs/corpres_b1_benchmark_paths_v1.json'),
        'readout':f'new 256->128->42 GELU classifier, trained on train only, {args.readout_steps} updates; frozen thereafter',
        'model_selection':'last update; no test or early stopping','training_device':args.device,'pairs_per_endpoint':args.pairs_per_endpoint}
    save_json(args.run/'config.json',cfg);save_json(args.run/'environment.json',environment())
    save_json(args.run/'execution_code.json',code_snapshot(args.run))
    data={fold:torch.tensor(rows['x'],dtype=torch.float32,device=device) for fold,rows in folds.items()}
    target={fold:torch.tensor(rows['label'],dtype=torch.long,device=device) for fold,rows in folds.items()}
    readout=PhonemeReadout(256,len(labels)).to(device);optimizer=torch.optim.Adam(readout.parameters(),lr=.002)
    counts=np.bincount(folds['train']['label'],minlength=len(labels))
    weight=torch.tensor(1/np.sqrt(np.maximum(counts,1)),dtype=torch.float32,device=device);weight/=weight.mean()
    loss_fn=torch.nn.CrossEntropyLoss(weight=weight)
    generator=torch.Generator(device=device).manual_seed(17)
    for step in range(args.readout_steps):
        take=torch.randint(len(data['train']),(256,),generator=generator,device=device)
        loss=loss_fn(readout(data['train'][take]),target['train'][take]);optimizer.zero_grad();loss.backward();optimizer.step()
    readout.eval().requires_grad_(False)
    torch.save(readout.state_dict(),output/'phoneme-readout.pt')
    with torch.no_grad():
        prediction=readout(data['validation']).argmax(1)
    confusion=np.zeros((len(labels),len(labels)),dtype=np.int64)
    np.add.at(confusion,(folds['validation']['label'],prediction.cpu().numpy()),1)
    perclass={label:float(confusion[i,i]/confusion[i].sum()) if confusion[i].sum() else None for i,label in enumerate(labels)}
    save_json(args.run/'results/readout.json',{'validation_accuracy':float(np.trace(confusion)/confusion.sum()),
        'macro_accuracy':float(np.mean([v for v in perclass.values() if v is not None])),
        'perclass_accuracy':perclass,'confusion':confusion.tolist(),'labels':labels,
        'weights_sha256':sha256(output/'phoneme-readout.pt'),'not_historical_classifier':True})
    prototypes=np.stack([folds['train']['x'][folds['train']['label']==i].mean(axis=0) if counts[i] else np.zeros(256,dtype=np.float32) for i in range(len(labels))])
    pair_qa=[];metrics=[];curves=[];model_records=[]
    def build_pairs(fold,paths,seed):
        rng=np.random.default_rng(seed);rows=folds[fold]
        by_utterance=collections.defaultdict(lambda:collections.defaultdict(list))
        for i,(u,label) in enumerate(zip(rows['utterance'],rows['label'])):by_utterance[int(u)][int(label)].append(i)
        by_speaker_label=collections.defaultdict(list)
        for i,(speaker,label) in enumerate(zip(rows['speaker'],rows['label'])):by_speaker_label[int(speaker),int(label)].append(i)
        by_speaker_label={k:np.array(v,dtype=np.int64) for k,v in by_speaker_label.items()}
        family_codes={family:i for i,family in enumerate(sorted({r['family'] for r in index['utterances']}))}
        row_families=np.array([family_codes[index['utterances'][int(u)]['family']] for u in rows['utterance']])
        groups=collections.defaultdict(list)
        for path in paths:groups[path['source'],path['target']].append(path)
        output_pairs=[];options=[];unsupported=[]
        for (source,destination),routes in sorted(groups.items()):
            if source not in label_id or destination not in label_id:continue
            a,b=label_id[source],label_id[destination]
            eligible=[u for u,values in by_utterance.items() if a in values and (b in values or args.pairing=='disjoint_utterance')]
            if not eligible:unsupported.append([source,destination]);continue
            made=0
            for _ in range(args.pairs_per_endpoint):
                u=int(rng.choice(eligible));s=int(rng.choice(by_utterance[u][a]))
                if args.pairing=='within_utterance':t=int(rng.choice(by_utterance[u][b]))
                else:
                    choices=by_speaker_label.get((int(rows['speaker'][s]),b),np.empty(0,dtype=np.int64))
                    choices=choices[(rows['utterance'][choices]!=u)&(row_families[choices]!=row_families[s])]
                    if not len(choices):continue
                    t=int(rng.choice(choices))
                output_pairs.append((s,t))
                made+=1
                options.append([[action_id[json.dumps(action,sort_keys=True)] for action in route['actions']] for route in routes])
            if not made:unsupported.append([source,destination])
        if not output_pairs:raise ValueError('No within-utterance pairs for '+fold)
        return np.array(output_pairs),options,unsupported
    def evaluate(predicted,truth,intermediate):
        with torch.no_grad():
            return {'mse':float(((predicted-data['validation'][truth])**2).mean()),
                'phoneme_error':float((readout(predicted).argmax(1)!=target['validation'][truth]).float().mean()),
                'real_target_phoneme_error':float((readout(data['validation'][truth]).argmax(1)!=target['validation'][truth]).float().mean()),
                'intermediate_phoneme_error':float((readout(intermediate).argmax(1)!=intermediate_truth).float().mean())}
    for experiment in cfg['experiments']:
        pairs,options,missing=build_pairs('train',design[experiment]['train'],17)
        validation,voptions,vmissing=build_pairs('validation',design[experiment]['validation'],42)
        s,t=pairs.T;vs,vt=validation.T
        pair_qa.append({'experiment':experiment,'train_pairs':len(pairs),'validation_pairs':len(validation),
            'train_endpoint_pairs_unsupported':missing,'validation_endpoint_pairs_unsupported':vmissing,
            'validation_source_utterances':len(set(folds['validation']['utterance'][vs].tolist()))})
        # Evaluate each valid validation order on the same individual endpoints.
        expanded=[(i,a) for i,choices in enumerate(voptions) for a in choices]
        which=np.array([i for i,a in expanded]);va=torch.tensor([a for i,a in expanded]);evs=vs[which];evt=vt[which]
        intermediate_ids=np.array([label_id[apply_feature_action(graph['labels'],labels[int(folds['validation']['label'][source])],json.loads(actions[int(sequence[0])]))] for source,sequence in zip(evs,va.numpy())])
        intermediate_truth=torch.tensor(intermediate_ids,device=device)
        np.savez(args.arrays/(args.run.name+'-'+experiment+'-pairs.npz'),train_pairs=pairs,
            validation_sources=evs,validation_targets=evt,validation_actions=va.numpy(),validation_intermediate_ids=intermediate_ids)
        for name,pred,interim in [('identity',data['validation'][evs],data['validation'][evs]),('oracle_train_prototype',torch.tensor(prototypes[folds['validation']['label'][evt]],device=device),torch.tensor(prototypes[intermediate_ids],device=device))]:
            metrics.append({'experiment':experiment,'model':name,'width':0,'seed':0,'parameters':0,**evaluate(pred,evt,interim)})
        # Least-squares shared per-action shifts fitted only to composite endpoint differences.
        A=np.zeros((len(pairs),len(actions)))
        for i,choices in enumerate(options):
            for action in choices[0]:A[i,action]+=1
        shifts=np.linalg.lstsq(A,folds['train']['x'][t]-folds['train']['x'][s],rcond=None)[0]
        shifted=data['validation'][evs]+torch.tensor(shifts[va.numpy()].sum(axis=1),dtype=torch.float32,device=device)
        interim_shift=data['validation'][evs]+torch.tensor(shifts[va.numpy()[:,0]],dtype=torch.float32,device=device)
        metrics.append({'experiment':experiment,'model':'shared_action_shift','width':0,'seed':0,'parameters':int(shifts.size),**evaluate(shifted,evt,interim_shift)})
        for condition in cfg['conditions']:
            for width in cfg['widths']:
                for seed in cfg['seeds']:
                    torch.manual_seed(seed);rng=np.random.default_rng(seed)
                    model=SharedPredictor(256,len(actions),width=width,depth=args.depth,conditional=condition!='no_action').to(device)
                    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
                    for step in range(args.steps):
                        take=rng.integers(0,len(pairs),256)
                        codes=torch.tensor([options[i][int(rng.integers(len(options[i]))) if condition=='variable_paths' else 0] for i in take],device=device)
                        initial=data['train'][s[take]]
                        if condition=='action_only':initial=torch.zeros_like(initial)
                        predicted=model(initial,codes)
                        loss=((predicted-data['train'][t[take]])**2).mean()
                        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                        if step%50==0:curves.append({'experiment':experiment,'condition':condition,'width':width,'seed':seed,'step':step,'train_mse':float(loss.detach())})
                    with torch.no_grad():
                        initial=data['validation'][evs]
                        predicted,states=model(torch.zeros_like(initial) if condition=='action_only' else initial,va.to(device),return_states=True)
                        values=evaluate(predicted,evt,states[0])
                    path=output/f'{experiment}-{condition}-{width}-{seed}.pt';torch.save(model.state_dict(),path)
                    model_records.append({'id':path.stem,'weights_sha256':sha256(path),'relative_path':path.resolve().relative_to(ROOT).as_posix()})
                    metrics.append({'experiment':experiment,'model':condition,'width':width,'seed':seed,
                        'parameters':sum(p.numel() for p in model.parameters()),**values})
                    print(experiment,condition,width,seed,values['mse'],flush=True)
    for name,records in [('metrics',metrics),('learning_curves',curves)]:
        (args.run/'tables').mkdir(exist_ok=True)
        with (args.run/f'tables/{name}.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    save_json(args.run/'results/pair_qa.json',pair_qa)
    save_json(args.run/'results/models.json',model_records)
    save_json(args.run/'results/summary.json',{'fits':len(model_records),'metrics':metrics,'final_test_evaluated':False,
        'limitations':['Development subset; widths/steps are pilot choices, not a minimum-capacity proof.',
            'Within-utterance observations are not counterfactual pairs.', 'New readout is an evaluator with its own errors, not ground truth.',
            'Unsupported endpoint pairs excluded explicitly; coverage conditions scope of conclusions.']})


if __name__=='__main__':main()
