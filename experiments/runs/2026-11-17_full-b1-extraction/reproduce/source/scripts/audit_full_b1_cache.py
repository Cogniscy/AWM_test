"""Post-extraction verification of every input hash, shard and segment record."""
import argparse
import collections
import json
import sys
import time
from pathlib import Path
from research_common import ROOT,sha256,save_json,environment
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.b1_cache import B1Cache


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();args.run.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((args.cache/'protocol.json').read_text(encoding='utf-8'))
    cache=B1Cache(args.cache,protocol)
    selection=json.loads((args.data/'selection.json').read_text(encoding='utf-8'))['selection']
    speakers=collections.Counter();reasons=collections.Counter();labels=collections.Counter()
    files=[];bad=[];audio_seconds=frames=means=segments=0;encoder_seconds=0.;peak=0
    earliest=None;latest=None;start=time.perf_counter()
    for index,item in enumerate(selection):
        stem=item['stem'];wav=args.data/'audio'/Path(stem+'.wav')
        b1=next(p for p in wav.parent.glob(wav.stem+'.*') if p.suffix.lower()=='.seg_b1')
        inputs={'wav':sha256(wav),'b1':sha256(b1)}
        record=cache.load(stem,inputs)
        if record is None:bad.append(stem);continue
        arrays,marker=cache.paths(stem);metadata=record['metrics']
        speakers[item['speaker']]+=1;audio_seconds+=metadata['duration'];frames+=metadata['frames']
        means+=metadata['pooled'];segments+=metadata['segments'];encoder_seconds+=metadata['seconds']
        peak=max(peak,metadata['cuda_peak_allocated'] or 0)
        for row in record['segments']:
            if row['row'] is not None:labels[row['label']]+=1
            else:reasons[row['exclusion']]+=1
        files.append({'stem':stem,'arrays_sha256':record['npz_sha256'],'metadata_sha256':sha256(marker),'inputs':inputs})
        timestamp=arrays.stat().st_mtime;earliest=timestamp if earliest is None else min(earliest,timestamp)
        latest=timestamp if latest is None else max(latest,timestamp)
        if (index+1)%1000==0:print('Verified',index+1,'/',len(selection),flush=True)
    result={'expected':len(selection),'verified':len(files),'invalid_or_missing':bad,'all_verified':not bad,
        'audio_seconds':audio_seconds,'audio_hours':audio_seconds/3600,'frames':frames,'pooled_segments':means,
        'segments':segments,'exclusion_counts':dict(reasons),'speaker_utterances':dict(speakers),
        'pooled_raw_label_counts':dict(labels),'encoder_seconds_stored':encoder_seconds,'max_cuda_allocated_bytes':peak,
        'artifact_mtime_span_seconds_including_pauses':latest-earliest if latest is not None else None,
        'post_audit_seconds':time.perf_counter()-start,'protocol_sha256':sha256(args.cache/'protocol.json'),
        'limitations':['Input and data integrity audit; no expert acoustic boundary validation.',
            'mtime span is an observed file-generation span including pauses, not a controlled speed benchmark.',
            'Final-test embeddings verified for integrity only, not used for model evaluation.']}
    save_json(args.run/'results/summary.json',result)
    save_json(args.run/'results/external_artifacts.json',files)
    save_json(args.run/'environment.json',environment())
    print(json.dumps({k:v for k,v in result.items() if k not in ['pooled_raw_label_counts']},indent=2))
    if bad:raise ValueError('Invalid shards remain; resume extraction before accepting cache')


if __name__=='__main__':main()
