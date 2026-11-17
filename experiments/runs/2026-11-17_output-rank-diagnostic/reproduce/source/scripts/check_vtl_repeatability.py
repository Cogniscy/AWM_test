"""Measure simulator repeatability and encoder sensitivity before an H4 benchmark."""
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
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_vtl-repeatability')
    parser.add_argument('--output',type=Path,default=ROOT/'local-data/vtl-repeatability')
    args=parser.parse_args()
    run=args.run;run.mkdir(parents=True,exist_ok=False)
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(17)
    vtl=VocalTractLab(ROOT/'local-models/vtl/API')
    encoder=HubertSoftEncoder(str(ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'),'cpu')
    rows=[];vectors={};signals={}
    try:
        for base in ['a','i','u']:
            original=vtl.shape(base)
            for flags in itertools.product([0,1],repeat=2):
                q=original.copy()
                for flag,name,scale in zip(flags,['LP','TCY'],[.15,.08]):
                    i=vtl.names.index(name)
                    q[i]=np.clip(q[i]+flag*scale*(vtl.maximum[i]-vtl.minimum[i]),vtl.minimum[i],vtl.maximum[i])
                geometry=vtl.tube(q)
                for repeat in range(3):
                    signal=vtl.synthesize(q);tag=base+'-'+''.join(map(str,flags))+'-'+str(repeat)
                    path=output/(tag+'.wav')
                    with wave.open(str(path),'wb') as wav:
                        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(vtl.sr)
                        wav.writeframes((np.clip(signal,-1,1)*32767).astype('<i2').tobytes())
                    z=encoder.encode(read_wav(path)).vectors.mean(axis=0);z/=max(np.linalg.norm(z),1e-12)
                    steady=signal[len(signal)//2:];spectrum=np.abs(np.fft.rfft(steady*np.hanning(len(steady))))**2
                    frequencies=np.fft.rfftfreq(len(steady),1/vtl.sr)
                    rms=float(np.sqrt(np.mean(steady**2)));centroid=float((spectrum*frequencies).sum()/max(spectrum.sum(),1e-20))
                    vectors[base,flags,repeat]=z;signals[base,flags,repeat]=signal
                    rows.append({'id':tag,'base':base,'flags':list(flags),'repeat':repeat,'requested_q':q.tolist(),
                        'tube':geometry,'wav_sha256':sha256(path),'rms':rms,'spectral_centroid_hz':centroid,
                        'peak':float(np.abs(signal).max()),'clipped_samples':int((np.abs(signal)>1).sum())})
        repeat_errors=[];effects=[];wave_differences=[]
        for base in ['a','i','u']:
            for flags in itertools.product([0,1],repeat=2):
                for a,b in itertools.combinations(range(3),2):
                    repeat_errors.append(float(np.mean((vectors[base,flags,a]-vectors[base,flags,b])**2)))
                    wave_differences.append(float(np.max(np.abs(signals[base,flags,a]-signals[base,flags,b]))))
            for action,flags in [('LP',(1,0)),('TCY',(0,1)),('LP+TCY',(1,1))]:
                initial=np.mean([vectors[base,(0,0),i] for i in range(3)],axis=0)
                final=np.mean([vectors[base,flags,i] for i in range(3)],axis=0)
                effects.append({'base':base,'action':action,'mean_embedding_mse':float(np.mean((initial-final)**2))})
        save_json(run/'results/samples.json',rows)
        save_json(run/'results/summary.json',{'samples':len(rows),'repeats_per_state':3,'encoder_device':'cpu',
            'repeat_embedding_mse_mean':float(np.mean(repeat_errors)),'repeat_embedding_mse_max':max(repeat_errors),
            'repeat_wave_max_difference':max(wave_differences),'effects':effects,
            'speaker_sha256':sha256(ROOT/'local-models/vtl/API/JD2.speaker'),
            'dll_sha256':sha256(ROOT/'local-models/vtl/API/VocalTractLabApi.dll'),
            'encoder_sha256':sha256(ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'),
            'interpretation':'Feasibility and measurement sensitivity only; no learned intervention predictor or H4 decision.',
            'noise_warning':'API reset is not an exposed random-seed control; use repeat distributions unless coupling is established.'})
        np.savez(output/'embeddings.npz',**{row['id']:vectors[row['base'],tuple(row['flags']),row['repeat']] for row in rows})
        save_json(run/'environment.json',environment())
        print('VTL repeatability:',max(wave_differences),'wave max;',max(repeat_errors),'embedding max MSE')
    finally:vtl.close()


if __name__=='__main__':main()
