"""Resumable audited B1 extraction; full utterance HuBERT context, atomic shards."""
import argparse
import json
import sys
import time
import wave
from pathlib import Path
from research_common import ROOT,sha256,environment,save_json
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.b1_cache import B1Cache,atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--selection',type=Path,help='Optional subset manifest over the same prepared audio root')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--stop-after',type=int,default=0,help='Controlled interruption after N newly completed utterances')
    args=parser.parse_args()
    import numpy as np
    import torch
    import torchaudio
    from phoneme_embeddings.audio import read_wav
    from phoneme_embeddings.audited_b1 import read_b1,pool_centers,hubert_centers
    from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
    torch.manual_seed(17);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    protocol={'version':'audited-b1-center-full-utterance-v2','model':sha256(args.checkpoint),
        'encoder':sha256(ROOT/'src/phoneme_embeddings/encoders/hubert_model.py'),
        'adapter':sha256(ROOT/'src/phoneme_embeddings/encoders/hubert_soft.py'),
        'b1':sha256(ROOT/'src/phoneme_embeddings/audited_b1.py'),
        'selection':sha256(args.selection or args.data/'selection.json'),'torch':torch.__version__,'torchaudio':torchaudio.__version__,
        'device':args.device,'dtype':'float32','normalization':'none','resample_sr':16000}
    cache=B1Cache(args.output,protocol)
    args.run.mkdir(parents=True,exist_ok=True)
    marker=args.run/'config.json'
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))!=protocol:raise ValueError('Run protocol mismatch')
    atomic_json(marker,protocol)
    if not (args.run/'environment.json').exists():save_json(args.run/'environment.json',environment())
    selection=json.loads((args.selection or args.data/'selection.json').read_text(encoding='utf-8'))['selection']
    computed=reused=0;records=[];encoder=None
    start=time.perf_counter();events=[]
    for item in selection:
        stem=item['stem'];wav_path=args.data/'audio'/Path(stem+'.wav')
        b1=next(p for p in wav_path.parent.glob(wav_path.stem+'.*') if p.suffix.lower()=='.seg_b1')
        inputs={'wav':sha256(wav_path),'b1':sha256(b1)}
        record=cache.load(stem,inputs)
        if record is None:
            if encoder is None:encoder=HubertSoftEncoder(str(args.checkpoint),args.device)
            audio=read_wav(wav_path)
            with wave.open(str(wav_path),'rb') as handle:
                segments=read_b1(b1,handle.getframerate(),handle.getsampwidth(),handle.getnchannels(),handle.getnframes())
            if args.device=='cuda':torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
            t=time.perf_counter();frames=encoder.encode(audio)
            if args.device=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            expected=(int(np.ceil(len(audio.samples)*16000/audio.sample_rate)))//320
            if len(frames.vectors)!=expected:raise ValueError('Unexpected encoder frame count')
            means,rows=pool_centers(frames.vectors,segments)
            metrics={'duration':audio.duration,'seconds':elapsed,'frames':len(frames.vectors),
                'pooled':len(means),'segments':len(rows),'speaker':item['speaker'],
                'cuda_peak_allocated':torch.cuda.max_memory_allocated() if args.device=='cuda' else None}
            record=cache.store(stem,inputs,frames.vectors,means,hubert_centers(len(frames.vectors)),rows,metrics)
            computed+=1
        else:reused+=1
        records.append(record)
        if len(records)==1 or len(records)%50==0 or len(records)==len(selection) or args.stop_after and computed>=args.stop_after:
            atomic_json(args.run/'progress.json',{'total':len(selection),'visited':len(records),'computed':computed,
                'reused':reused,'last_stem':stem,'complete':len(records)==len(selection)})
        if args.stop_after and computed>=args.stop_after and len(records)<len(selection):break
    complete=len(records)==len(selection)
    output={'complete':complete,'total':len(selection),'visited':len(records),'computed':computed,'reused':reused,
        'wall_seconds':time.perf_counter()-start,
        'utterance_ids':[r['stem'] for r in records],
        'audio_seconds':sum(r['metrics']['duration'] for r in records),
        'frames':sum(r['metrics']['frames'] for r in records),'pooled_segments':sum(r['metrics']['pooled'] for r in records),
        'inference_seconds_stored':sum(r['metrics']['seconds'] for r in records),
        'max_cuda_allocated':max((r['metrics']['cuda_peak_allocated'] or 0 for r in records),default=0)}
    session=args.run/'sessions';session.mkdir(exist_ok=True)
    number=len(list(session.glob('*.json')))+1
    atomic_json(session/f'{number:03d}.json',output)
    if complete:
        atomic_json(args.run/'results/summary.json',output)
        atomic_json(args.run/'results/shards.json',[{'stem':r['stem'],'sha256':r['npz_sha256'],
            'inputs':r['inputs'],'metrics':r['metrics']} for r in records])
    print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
