"""Development-only coupled-noise geometric interventions; atomic targets withheld from T."""
import itertools
import argparse
import json
import sys
import wave
from pathlib import Path
import numpy as np
import torch
from research_common import ROOT,sha256,save_json,environment
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.vtl import VocalTractLab
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_controlled-vtl-pilot')
    parser.add_argument('--output',type=Path,default=ROOT/'local-data/controlled-vtl-pilot')
    args=parser.parse_args();run=args.run;run.mkdir(parents=True,exist_ok=False)
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(17)
    vtl=VocalTractLab(ROOT/'local-models/vtl/API')
    encoder=HubertSoftEncoder(str(ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'),'cpu')
    rng=np.random.default_rng(2026)
    names=['LP','TCY','JA'];scales=[.15,.08,.05]
    positions=[vtl.names.index(name) for name in names]
    minima=np.array(vtl.minimum);maxima=np.array(vtl.maximum);deltas=(maxima-minima)[positions]*scales
    bases=np.stack([vtl.shape(name) for name in ['a','i','u']])
    cfg={'role':'H4 development pilot, not confirmatory','bases':16,'train_base_ids':list(range(12)),
        'validation_base_ids':list(range(12,16)),'train_noise_seeds':[17,42],'validation_noise_seeds':[2026],
        'base_selection_seed':2026,'actions':names,'delta':deltas.tolist(),
        'training_targets':'two-action endpoints only: AB,AC,BC; no atomic/intermediate targets used for fitting T',
        'validation_targets':'atomics, known two-action sets on new bases, and unseen ABC length3/permutations',
        'generator':'VTL2.4 JD2 with verified Windows ucrtbase srand + API reset; full binary hashes recorded',
        'domain':'steady phonation, one synthetic anatomy; geometric increments, not Russian phonological features'}
    save_json(run/'config.json',cfg)
    vectors={};records=[]
    try:
        for base_id in range(16):
            q=rng.dirichlet([2.,2.,2.])@bases
            for name in ['LP','TCY','JA','TCX','LD']:
                i=vtl.names.index(name);q[i]+=rng.normal(0,.015)*(maxima[i]-minima[i])
            q=np.clip(q,minima,maxima)
            for position,delta in zip(positions,deltas):q[position]=min(q[position],maxima[position]-delta-.001)
            seeds=[17,42] if base_id<12 else [2026]
            for seed in seeds:
                for bits in itertools.product([0,1],repeat=3):
                    state=q.copy()
                    for bit,position,delta in zip(bits,positions,deltas):state[position]+=bit*delta
                    tag=f'b{base_id:02d}-s{seed}-'+''.join(map(str,bits))
                    signal=vtl.synthesize(state,c_seed=seed)
                    if np.max(np.abs(signal))>1:raise ValueError('Clipping would invalidate fixed waveform scale')
                    path=output/(tag+'.wav')
                    with wave.open(str(path),'wb') as wav:
                        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(vtl.sr)
                        wav.writeframes((signal*32767).astype('<i2').tobytes())
                    z=encoder.encode(read_wav(path)).vectors.mean(axis=0);z/=max(np.linalg.norm(z),1e-12)
                    vectors[tag]=z
                    records.append({'id':tag,'base_id':base_id,'noise_seed':seed,'bits':list(bits),
                        'fold':'train' if base_id<12 else 'validation','q':state.tolist(),
                        'rms':float(np.sqrt(np.mean(signal**2))),'wav_sha256':sha256(path)})
                print('Encoded base',base_id,'seed',seed,flush=True)
        np.savez(output/'embeddings.npz',**vectors)
        save_json(output/'index.json',records)
        design=np.array([[1,1,0],[1,0,1],[0,1,1]])
        save_json(run/'results/summary.json',{'samples':len(records),'train_bases':12,'validation_bases':4,
            'train_anchor_states':24,'validation_anchor_states':4,'atomic_targets_used_for_training':False,
            'additive_composition_design_rank':int(np.linalg.matrix_rank(design)),
            'additive_design_note':'Full rank only identifies an additive average effect model, not arbitrary nonlinear factorization.',
            'embeddings_sha256':sha256(output/'embeddings.npz'),'index_sha256':sha256(output/'index.json'),
            'dll_sha256':sha256(ROOT/'local-models/vtl/API/VocalTractLabApi.dll'),
            'speaker_sha256':sha256(ROOT/'local-models/vtl/API/JD2.speaker'),
            'runtime_sha256':sha256(Path('C:/Windows/System32/ucrtbase.dll')),
            'encoder_sha256':sha256(ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'),
            'scope':'No final test; no C1-C4 thresholds or acoustic-output decoder; H4 pilot only.'})
        save_json(run/'environment.json',environment())
    finally:vtl.close()


if __name__=='__main__':main()
