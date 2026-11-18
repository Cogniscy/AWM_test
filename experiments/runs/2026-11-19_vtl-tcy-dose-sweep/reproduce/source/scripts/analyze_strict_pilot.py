"""Reconstruct validation pairs, verify metrics, add predicted-class symbolic controls.

Exploratory intervals are conditional on the single validation speaker, not H4 tests.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.compositional import SharedPredictor,PhonemeReadout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays',type=Path,default=ROOT/'local-data/b1-strict-arrays')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_strict-predictor-pilot')
    args=parser.parse_args();torch.set_num_threads(4)
    summary=json.loads((args.run/'results/summary.json').read_text(encoding='utf-8'))
    config=json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    index=json.loads((args.arrays/'index.json').read_text(encoding='utf-8'));labels=index['labels'];label_ids={label:i for i,label in enumerate(labels)}
    folds={fold:{key:np.load(args.arrays/fold/(key+'.npy')) for key in ['x','label','utterance']} for fold in ['train','validation']}
    graph=json.loads((ROOT/'configs/corpres_b1_graph_v1.json').read_text(encoding='utf-8'))
    design=json.loads((ROOT/'configs/corpres_b1_benchmark_paths_v1.json').read_text(encoding='utf-8'))
    actions=sorted({json.dumps(a,sort_keys=True) for exp in ['application','composition'] for paths in design[exp].values() for p in paths for a in p['actions']})
    action_ids={a:i for i,a in enumerate(actions)}
    prototypes=np.stack([folds['train']['x'][folds['train']['label']==i].mean(axis=0) for i in range(len(labels))])
    model_directory=Path(config.get('model_directory',str(args.arrays/'models')))
    readout=PhonemeReadout(256,len(labels));readout.load_state_dict(torch.load(model_directory/'phoneme-readout.pt',weights_only=True,map_location='cpu'));readout.eval().requires_grad_(False)
    readout_record=json.loads((args.run/'results/readout.json').read_text(encoding='utf-8'))
    assert sha256(model_directory/'phoneme-readout.pt')==readout_record['weights_sha256']
    model_digests={r['id']:r['weights_sha256'] for r in json.loads((args.run/'results/models.json').read_text(encoding='utf-8'))}
    by_utterance=collections.defaultdict(lambda:collections.defaultdict(list))
    validation=folds['validation']
    for i,(u,label) in enumerate(zip(validation['utterance'],validation['label'])):by_utterance[int(u)][int(label)].append(i)
    results=[];intervals=[];checks=[];cross_utterance=[];endpoint_rows=[];external_records=[]
    for experiment in ['application','composition']:
        groups=collections.defaultdict(list)
        for path in design[experiment]['validation']:groups[path['source'],path['target']].append(path)
        rng=np.random.default_rng(42);sources=[];targets=[];codes=[]
        for (source,target),routes in sorted(groups.items()):
            a,b=label_ids[source],label_ids[target]
            eligible=[u for u,values in by_utterance.items() if a in values and b in values]
            if not eligible:continue
            for _ in range(20):
                u=int(rng.choice(eligible));s=int(rng.choice(by_utterance[u][a]));t=int(rng.choice(by_utterance[u][b]))
                for route in routes:
                    sources.append(s);targets.append(t);codes.append([action_ids[json.dumps(action,sort_keys=True)] for action in route['actions']])
        sources=np.array(sources);targets=np.array(targets);codes=torch.tensor(codes)
        saved_pairs=args.arrays/(args.run.name+'-'+experiment+'-pairs.npz')
        intermediate_truth=None
        if saved_pairs.is_file():
            with np.load(saved_pairs,allow_pickle=False) as pairs:
                sources=pairs['validation_sources'];targets=pairs['validation_targets'];codes=torch.tensor(pairs['validation_actions'])
                if 'validation_intermediate_ids' in pairs:intermediate_truth=pairs['validation_intermediate_ids']
        x=torch.tensor(validation['x'][sources]);y=torch.tensor(validation['x'][targets]);truth=validation['label'][targets]
        families=np.array([index['utterances'][int(u)]['family'] for u in validation['utterance'][sources]])
        unique=sorted(set(families));predictions={}
        def metrics(z):
            with torch.no_grad():p=readout(z).argmax(1).numpy()
            return {'mse':float(((z-y)**2).mean()),'phoneme_error':float(np.mean(p!=truth))}
        identity=next(row for row in summary['metrics'] if row['experiment']==experiment and row['model']=='identity')
        assert abs(metrics(x)['mse']-identity['mse'])<1e-9
        with torch.no_grad():predicted=readout(x).argmax(1).numpy()
        out=[];invalid=0
        for initial,sequence in zip(predicted,codes.numpy()):
            state=dict(graph['labels'][labels[int(initial)]]['features'])
            valid=True
            for code in sequence:
                action=json.loads(actions[int(code)])
                if state.get(action['feature'])!=action['from']:valid=False;break
                state[action['feature']]=action['to']
            match=next((i for i,label in enumerate(labels) if graph['labels'][label]['features']==state),None) if valid else None
            if match is None:invalid+=1;match=int(initial)
            out.append(prototypes[match])
        symbolic=torch.tensor(np.stack(out),dtype=torch.float32)
        results.append({'experiment':experiment,'model':'predicted_class_symbolic_prototype',**metrics(symbolic),
            'invalid_symbolic_states':invalid,'pairs':len(targets),'families':len(unique)})
        predictions['predicted_class_symbolic_prototype']=symbolic.numpy()
        for condition in config['conditions']:
            for width in config['widths']:
                outputs=[]
                for seed in config['seeds']:
                    model=SharedPredictor(256,len(actions),width=width,depth=config.get('depth',1),conditional=condition!='no_action')
                    path=model_directory/f'{experiment}-{condition}-{width}-{seed}.pt'
                    assert sha256(path)==model_digests[path.stem], 'Changed checkpoint: '+str(path)
                    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));model.eval()
                    with torch.no_grad():
                        z,states=model(torch.zeros_like(x) if condition=='action_only' else x,codes,return_states=True)
                        classes=readout(z).argmax(1).numpy();mid_classes=readout(states[0]).argmax(1).numpy()
                    recorded=next(row for row in summary['metrics'] if row['experiment']==experiment and row['model']==condition and row['width']==width and row['seed']==seed)
                    checks.append(abs(metrics(z)['mse']-recorded['mse'])<1e-7)
                    checks.append(abs(float(np.mean(classes!=truth))-recorded['phoneme_error'])<1e-6)
                    if intermediate_truth is not None:
                        checks.append(abs(float(np.mean(mid_classes!=intermediate_truth))-recorded['intermediate_phoneme_error'])<1e-6)
                    for a,b in sorted(set(zip(validation['label'][sources].tolist(),truth.tolist()))):
                        take=(validation['label'][sources]==a)&(truth==b)
                        endpoint_rows.append({'experiment':experiment,'model':condition,'width':width,'seed':seed,
                            'source':labels[a],'target':labels[b],'pairs':int(take.sum()),
                            'mse':float(((z.numpy()[take]-y.numpy()[take])**2).mean()),
                            'phoneme_error':float(np.mean(classes[take]!=truth[take])),
                            'intermediate_phoneme_error':float(np.mean(mid_classes[take]!=intermediate_truth[take])) if intermediate_truth is not None else ''})
                    outputs.append(z.numpy())
                predicted_array=np.stack(outputs)
                # Average per-example losses across seeds, not embeddings (no ensemble score).
                errors=((predicted_array-validation['x'][targets][None,:,:])**2).mean(axis=2).mean(axis=0)
                group_errors=np.array([errors[families==family].mean() for family in unique])
                if config.get('pairing')!='disjoint_utterance':
                    bootstrap=np.random.default_rng(2026).choice(group_errors,size=(2000,len(group_errors)),replace=True).mean(axis=1)
                    intervals.append({'experiment':experiment,'model':condition,'width':width,'families':len(unique),
                        'family_macro_mse':float(group_errors.mean()),'exploratory_ci_low':float(np.quantile(bootstrap,.025)),
                        'exploratory_ci_high':float(np.quantile(bootstrap,.975)),
                        'scope':'single validation speaker; family bootstrap, mean losses across seeds; unadjusted exploratory interval'})
                predictions[f'{condition}-{width}']=predicted_array
        external=args.arrays/f'{args.run.name}-{experiment}-validation-predictions.npz'
        np.savez(external,sources=sources,targets=targets,actions=codes.numpy(),**predictions)
        external_records.append({'experiment':experiment,'path':str(external.resolve()),'sha256':sha256(external),
            'pairs_sha256':sha256(saved_pairs) if saved_pairs.is_file() else None})
        # Context leakage diagnostic: targets from a different WAV and text family,
        # with the same target class and validation speaker. No refitting or test access.
        different_targets=[];valid=[];random=np.random.default_rng(67)
        all_families=np.array([index['utterances'][int(u)]['family'] for u in validation['utterance']])
        for i,(source,label) in enumerate(zip(sources,truth)):
            choices=np.flatnonzero((validation['label']==label)&(validation['utterance']!=validation['utterance'][source])&(all_families!=families[i]))
            if len(choices):valid.append(i);different_targets.append(int(random.choice(choices)))
        for name,pred in predictions.items():
            if pred.ndim==2:pred=pred[None,:,:]
            cross_utterance.append({'experiment':experiment,'model':name,'pairs':len(valid),
                'same_utterance_mse':float(np.mean((pred[:,valid,:]-validation['x'][targets[valid]][None,:,:])**2)),
                'different_utterance_mse':float(np.mean((pred[:,valid,:]-validation['x'][different_targets][None,:,:])**2)),
                'note':'Same target classes and speaker; different waveform and text family. Descriptive posthoc control.'})
    if not all(checks):raise ValueError('Reloaded checkpoint metrics disagree')
    save_json(args.run/'results/posthoc_controls.json',{'controls':results,'exploratory_intervals':intervals,
        'checkpoint_metrics_reproduced':all(checks),'checked_models':len(model_digests),'metric_checks':len(checks),'final_test_evaluated':False,
        'cross_utterance_control':cross_utterance,
        'context_warning':'Same-utterance sources can attend to target audio. Disjoint-utterance mode avoids that direct overlap but is still observational; no single-family CI for two-way target dependence.',
        'note':'Symbolic predicted-class control added after initial pilot fits; no confirmatory decisions or threshold selection.'})
    save_json(args.run/'results/external_predictions.json',external_records)
    with (args.run/'tables/endpoint_diagnostics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(endpoint_rows[0]));writer.writeheader();writer.writerows(endpoint_rows)
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
