"""Re-synthesize every generated state from recorded q/seed and check exact PCM input."""
import json
import argparse
import sys
import wave
from pathlib import Path
import numpy as np
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.vtl import VocalTractLab


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'local-data/controlled-vtl-pilot')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_controlled-vtl-pilot')
    args=parser.parse_args();data=args.data
    records=json.loads((data/'index.json').read_text(encoding='utf-8'))
    vtl=VocalTractLab(ROOT/'local-models/vtl/API');checks=[]
    try:
        order=np.random.default_rng(73).permutation(len(records))
        for i,position in enumerate(order):
            row=records[int(position)]
            signal=vtl.synthesize(np.array(row['q']),c_seed=row['noise_seed'])
            if np.max(np.abs(signal))>1:raise ValueError('Re-synthesis would clip')
            generated=(signal*32767).astype('<i2')
            with wave.open(str(data/(row['id']+'.wav')),'rb') as wav:
                saved=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2')
            equal=bool(np.array_equal(generated,saved))
            checks.append({'id':row['id'],'pcm_exact':equal})
            if i%32==0:print('Verified',i+1,flush=True)
        summary={'states':len(checks),'mismatches':sum(not r['pcm_exact'] for r in checks),
            'complete':True,'checks':checks,'verification_order':'shuffled with seed 73 to test history independence',
            'index_sha256':sha256(data/'index.json'),
            'scope':'Exact PCM model inputs for this DLL/runtime/speaker, not a cross-platform guarantee.'}
        save_json(data/'verification.json',summary)
        save_json(args.run/'results/verification.json',summary)
        if summary['mismatches']:raise ValueError('Seed/control reset failed on generated domain')
        print('Verified all',len(checks),'PCM waveforms exactly.',flush=True)
    finally:vtl.close()


if __name__=='__main__':main()
