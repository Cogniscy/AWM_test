"""Small physical-intervention feasibility set using the official VTL 2.4 C API.

This is not an H4 confirmatory evaluation or a phonological action mapping.
"""
import ctypes as ct
import argparse
import itertools
import json
import os
import wave
from pathlib import Path
import numpy as np
from research_common import ROOT,sha256,save_json,environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_vtl-feasibility')
    parser.add_argument('--output',type=Path,default=ROOT/'local-data/vtl-feasibility')
    args=parser.parse_args()
    root=ROOT/'local-models/vtl';api=root/'API'
    run=args.run;run.mkdir(parents=True,exist_ok=False)
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    handle=os.add_dll_directory(str(api));dll=ct.CDLL(str(api/'VocalTractLabApi.dll'))
    dll.vtlInitialize.argtypes=[ct.c_char_p];dll.vtlInitialize.restype=ct.c_int
    def check(code):
        if code!=0:raise RuntimeError('VTL API error '+str(code))
    check(dll.vtlInitialize(str(api/'JD2.speaker').encode('utf-8')))
    try:
        version=ct.create_string_buffer(256);dll.vtlGetVersion(version)
        sr,tubes,tract_n,glottis_n=ct.c_int(),ct.c_int(),ct.c_int(),ct.c_int()
        check(dll.vtlGetConstants(ct.byref(sr),ct.byref(tubes),ct.byref(tract_n),ct.byref(glottis_n)))
        T=ct.c_double*tract_n.value;G=ct.c_double*glottis_n.value
        names=ct.create_string_buffer(32*tract_n.value);low,high,neutral=T(),T(),T()
        check(dll.vtlGetTractParamInfo(names,low,high,neutral));names=names.value.decode().split()
        gnames=ct.create_string_buffer(32*glottis_n.value);glow,ghigh,gneutral=G(),G(),G()
        check(dll.vtlGetGlottisParamInfo(gnames,glow,ghigh,gneutral))
        gnames=gnames.value.decode().split()
        save_json(run/'api.json',{'version':version.value.decode(),'sample_rate':sr.value,
            'tract_names':names,'minimum':list(low),'maximum':list(high),'neutral':list(neutral),
            'glottis_names':gnames,'glottis_neutral':list(gneutral)})
        # Two geometric parameters, not labels such as +voice or phoneme identity.
        actions={'LP':.15*(high[names.index('LP')]-low[names.index('LP')]),
                 'TCY':.08*(high[names.index('TCY')]-low[names.index('TCY')])}
        records=[]
        for base in ['a','i','u']:
            shape=T();check(dll.vtlGetTractParams(base.encode(),shape))
            base_q=np.array(shape)
            for flags in itertools.product([0,1],repeat=2):
                q=base_q.copy()
                for flag,(name,delta) in zip(flags,actions.items()):
                    index=names.index(name)
                    q[index]=np.clip(q[index]+flag*delta,low[index],high[index])
                tract=T(*q);glottis=G(*gneutral)
                pressure_index=1
                glottis[pressure_index]=0
                check(dll.vtlResetTractSynthesis())
                empty=(ct.c_double*1)();check(dll.vtlSynthesisAddTract(0,empty,tract,glottis))
                ramp_count=int(.05*sr.value);steady_count=int(.45*sr.value)
                ramp=(ct.c_double*ramp_count)();steady=(ct.c_double*steady_count)()
                glottis[pressure_index]=8000
                check(dll.vtlSynthesisAddTract(ramp_count,ramp,tract,glottis))
                check(dll.vtlSynthesisAddTract(steady_count,steady,tract,glottis))
                signal=np.concatenate([np.array(ramp),np.array(steady)])
                if not np.isfinite(signal).all() or np.max(np.abs(signal))<=0:raise ValueError('Invalid synthesis')
                tag=base+'-'+''.join(map(str,flags));path=output/(tag+'.wav')
                # Fixed global scaling only; no per-sample peak normalization.
                pcm=np.clip(signal,-1.,1.)
                with wave.open(str(path),'wb') as wav:
                    wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(sr.value)
                    wav.writeframes((pcm*32767).astype('<i2').tobytes())
                np.save(output/(tag+'.npy'),signal)
                records.append({'id':tag,'base':base,'flags':list(flags),'requested_q':q.tolist(),
                    'duration':len(signal)/sr.value,'rms':float(np.sqrt(np.mean(signal**2))),
                    'peak':float(np.abs(signal).max()),'clipped_samples':int((np.abs(signal)>1).sum()),'wav_sha256':sha256(path),
                    'raw_float_sha256':sha256(output/(tag+'.npy'))})
        save_json(run/'results/samples.json',records)
        save_json(run/'results/summary.json',{'samples':len(records),'bases':['a','i','u'],
            'geometric_actions':actions,'duration_total':sum(r['duration'] for r in records),
            'zip_sha256':sha256(root/'VTL2.4.zip'),'dll_sha256':sha256(api/'VocalTractLabApi.dll'),
            'speaker_sha256':sha256(api/'JD2.speaker'),'license':'GPL-3.0; official package license retained externally',
            'h4_status':'feasibility only; no predictor trained or C1-C4 decision',
            'limitations':['One synthetic speaker; no natural-speech generalization.',
                'Requested geometric controls are not yet mapped to Russian phonological features.',
                'Physical tract constraints may couple requested dimensions; effective geometry still needs auditing.',
                'API does not expose a random seed here; repeatability must be checked explicitly.',
                'No final-test split or power/threshold preregistration yet.']})
        save_json(run/'environment.json',environment())
        print('Synthesized',len(records),'geometric intervention samples')
    finally:
        dll.vtlClose();handle.close()


if __name__=='__main__':main()
