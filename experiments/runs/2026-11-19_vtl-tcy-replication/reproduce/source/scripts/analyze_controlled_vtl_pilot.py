"""Aggregate latent intervention tests and audit an independent acoustic readout.

Readout calibration uses only allowed training observations (000 and two-action
endpoints), never hidden atomic targets. Results remain exploratory.
"""
import argparse
import collections
import csv
import itertools
import json
import sys
import wave
from pathlib import Path
import numpy as np
import torch
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.compositional import SharedPredictor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_controlled-vtl-training-v2')
    parser.add_argument('--data',type=Path,default=ROOT/'local-data/controlled-vtl-pilot')
    parser.add_argument('--model-directory',type=Path,default=ROOT/'local-data/controlled-vtl-models-v2')
    args=parser.parse_args();run=args.run;data=args.data;models=args.model_directory
    config=json.loads((run/'config.json').read_text());rows=list(csv.DictReader((run/'tables/metrics.csv').open()))
    archive=np.load(data/'embeddings.npz',allow_pickle=False);index=json.loads((data/'index.json').read_text())
    by_id={r['id']:r for r in index}
    train=[r for r in index if r['fold']=='train' and sum(r['bits']) in (0,2)]
    val=[r for r in index if r['fold']=='validation']
    def observed(row):
        with wave.open(str(data/(row['id']+'.wav')),'rb') as wav:
            samples=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(float)/32767;sr=wav.getframerate()
        samples=samples[len(samples)//2:];spectrum=np.abs(np.fft.rfft(samples*np.hanning(len(samples))))**2
        frequency=np.fft.rfftfreq(len(samples),1/sr)
        centroid=float((spectrum*frequency).sum()/max(spectrum.sum(),1e-20))
        return np.array([row['q'][4],row['q'][9],row['q'][3],np.log(max(float(np.sqrt(np.mean(samples*samples))),1e-12)),centroid])
    fields=['requested_LP','requested_TCY','requested_JA','log_wave_RMS','spectral_centroid_Hz']
    x=np.stack([archive[r['id']] for r in train]).astype(float);y=np.stack([observed(r) for r in train])
    center=x.mean(0);mean=y.mean(0);scale=np.maximum(y.std(0),1e-12);cx=x-center
    weight=cx.T@np.linalg.solve(cx@cx.T+.01*np.eye(len(cx)),(y-mean)/scale)
    def readout(z):return ((np.asarray(z)-center)@weight)*scale+mean
    vx=np.stack([archive[r['id']] for r in val]);vy=np.stack([observed(r) for r in val])
    control={'fields':fields,'ridge':.01,'calibration_states':len(train),'validation_states':len(val),
        'calibration_ids':[r['id'] for r in train],
        'real_target_rmse':np.sqrt(np.mean((readout(vx)-vy)**2,axis=0)).tolist(),
        'real_target_normalized_rmse':np.sqrt(np.mean(((readout(vx)-vy)/scale)**2,axis=0)).tolist(),
        'constant_train_mean_normalized_rmse':np.sqrt(np.mean(((mean-vy)/scale)**2,axis=0)).tolist(),
        'notes':['Calibration only from source and composite endpoint training states.',
            'Requested geometry is not direct measured articulation; independent waveform summaries measured from PCM.',
            'Readout errors must pass their own future validation criterion before causal interpretation.',
            'Four validation bases, no confirmatory CI or C1-C4 decision.']}
    save_json(run/'results/acoustic_readout.json',control)
    aggregate=[];grouped=collections.defaultdict(list)
    for row in rows:grouped[row['model'],int(row['width']),row['kind']].append(row)
    for (model,width,kind),items in sorted(grouped.items()):
        per_seed=collections.defaultdict(list)
        for row in items:per_seed[int(row['seed'])].append(float(row['mse']))
        values=[float(np.mean(v)) for v in per_seed.values()]
        aggregate.append({'model':model,'width':width,'kind':kind,'mse_mean':float(np.mean(values)),
            'mse_sd_over_seeds':float(np.std(values,ddof=1)) if len(values)>1 else 0.,'independent_validation_bases':4})
    with (run/'tables/aggregate.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    save_json(run/'results/aggregate.json',aggregate)
    # Per-atomic-action scores prevent a large TCY effect from hiding a weak LP effect.
    atom=collections.defaultdict(list)
    for row in rows:
        if row['kind']=='atomic':atom[row['model'],int(row['width']),row['actions']].append(float(row['mse']))
    save_json(run/'results/atomic_by_action.json',[{'model':k[0],'width':k[1],'action':k[2],'mse':float(np.mean(v))} for k,v in sorted(atom.items())])
    print(json.dumps(control,indent=2))


if __name__=='__main__':main()
