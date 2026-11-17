"""Audit B1 structures, build exact-text/audio families and conservative split manifests."""
import argparse
import collections
import csv
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT/'src'))


def text_key(rows):
    text=' '.join(str(row[2]) for row in rows if str(row[2]).strip())
    text=unicodedata.normalize('NFC',text).casefold().replace('\u0451','\u0435')
    text=re.sub(r'\[[^]]*\]',' ',text)
    return ' '.join(re.findall(r'[^\W_]+',text,flags=re.UNICODE))


def audit_rows(params,rows,wav):
    sr,n,channels,width=wav
    if any(int(params.get(k,-1))!=v for k,v in [('SAMPLING_FREQ',sr),('N_CHANNEL',channels),('BYTE_PER_SAMPLE',width)]):return 'format_mismatch'
    if not rows:return 'no_markers'
    if int(params.get('N_LABEL',-1))!=len(rows):return 'label_count'
    offsets=[r[0] for r in rows]
    if any(p<0 or p>n*width*channels for p in offsets):return 'out_of_bounds'
    if any(p%(width*channels) for p in offsets):return 'unaligned_byte_boundary'
    if any(b<=a for a,b in zip(offsets,offsets[1:])):return 'nonincreasing'
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,default=ROOT.parent/'inspection/corpres_full/corpres_index.sqlite')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_b1-design-audit')
    args=parser.parse_args();args.run.mkdir(parents=True,exist_ok=False)
    c=sqlite3.connect('file:'+args.index.resolve().as_posix()+'?mode=ro',uri=True)
    waves={s:(sr,n,channels,width) for s,sr,n,channels,width in c.execute('select stem,sr,n,channels,width from wav')}
    print('Reading word layers',flush=True)
    texts={s:text_key(json.loads(rows)) for s,rows in c.execute("select stem,rows from layers where layer='Y1'")}
    md5s={}
    for stem,content in c.execute("select stem,content from metadata where kind='.json'"):
        md5=json.loads(content).get('wave_md5')
        if md5:md5s[stem]=md5
    parents={stem:stem for stem in waves}
    def find(s):
        while parents[s]!=s:parents[s]=parents[parents[s]];s=parents[s]
        return s
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parents[max(a,b)]=min(a,b)
    seen_text={};seen_audio={}
    for stem in sorted(waves):
        for value,seen in [(texts.get(stem),seen_text),(md5s.get(stem),seen_audio)]:
            if value:
                if value in seen:union(stem,seen[value])
                else:seen[value]=stem
    old_pilot=json.loads((ROOT/'local-data/b1-pilot/selection.json').read_text())['selection']
    pilot_roots={find(row['stem']) for row in old_pilot}
    members=collections.defaultdict(list)
    for stem in sorted(waves):members[find(stem)].append(stem)
    families={root:hashlib.sha256('\n'.join(stems).encode()).hexdigest() for root,stems in members.items()}
    assignments={root:'development' if root in pilot_roots else
        ('train' if int(families[root][:8],16)%10<8 else 'validation' if int(families[root][:8],16)%10==8 else 'test') for root in members}
    inventory=[];eligible=[];excluded=[];counts=collections.Counter();labels=collections.Counter()
    print('Auditing B1 layers',flush=True)
    for stem,layer,parameters,raw in c.execute("select stem,layer,parameters,rows from layers where lower(layer)='b1' order by stem"):
        if stem not in waves:excluded.append({'stem':stem,'reason':'missing_wav'});continue
        rows=json.loads(raw);error=audit_rows(json.loads(parameters),rows,waves[stem])
        sr,n,channels,width=waves[stem];speaker=stem.split('/')[1];root=find(stem)
        # Unknown transcript is retained for extraction, excluded from benchmark split.
        family_split=assignments[root] if texts.get(stem) else 'unresolved_text'
        record={'stem':stem,'speaker':speaker,'duration':n/sr,'layer':layer,
            'family':families[root],'family_split':family_split,'speaker_split':'validation' if speaker=='Mikhail' else 'test' if speaker=='Victoria' else 'train',
            'has_text':bool(texts.get(stem)),'structural_exclusion':error or '',
            'marker_count':len(rows),'source_rows_sha256':hashlib.sha256(raw.encode()).hexdigest()}
        inventory.append(record);counts[(speaker,error or 'eligible')]+=1
        if error:excluded.append({'stem':stem,'reason':error});continue
        labels.update(row[2].strip() for row in rows[:-1])
        eligible.append({'stem':stem,'speaker':speaker,'duration':n/sr})
    for name,records in [('inventory',inventory),('exclusions',excluded)]:
        (args.run/'tables').mkdir(exist_ok=True)
        with (args.run/f'tables/{name}.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    save_json(args.run/'full_selection.json',{'selection':eligible,'role':'label-independent extraction inventory; final test embeddings must remain sealed from model selection'})
    eligible_stems={r['stem'] for r in eligible}
    long_selection=[]
    for speaker in ['Alexander','Galina','Maria','Petr','Vladimir']:
        options=[r for r in inventory if r['speaker']==speaker and not r['structural_exclusion']
                 and r['family_split'] in ('train','development') and r['duration']>=15]
        options.sort(key=lambda r:r['duration'])
        for i in sorted({0,len(options)//2,len(options)-1}):
            if options:long_selection.append({k:options[i][k] for k in ['stem','speaker','duration']})
    save_json(args.run/'long_selection.json',{'selection':long_selection,'role':'development-only long utterance QA'})
    save_json(args.run/'split_manifest.json',{'version':'exact-text-md5-families-v1','family_assignment':'sha256(sorted family members) first8hex mod10: 0..7 train,8 validation,9 test; pilot families development',
        'speaker_axes':{'train':['Alexander','Galina','Maria','Petr','Vladimir'],'validation':['Mikhail'],'test':['Victoria']},
        'train_rule':'speaker=train AND family=train; development families reserved for pilot',
        'validation_rule':'speaker=validation AND family=validation',
        'final_joint_rule':'speaker=test AND family=test',
        'diagnostics':['speaker=train,family=test: new text','speaker=test,family=train: new speaker, known text family'],
        'limitations':['Exact normalized transcripts and metadata MD5 only; near-duplicate sentences not automatically removed.',
            'Speaker population n=7; validation/test each one speaker.','Split frozen before new benchmark training; no causal claim.']})
    split_counts=collections.Counter((r['speaker_split'],r['family_split']) for r in inventory if not r['structural_exclusion'])
    save_json(args.run/'results/summary.json',{'index_sha256':sha256(args.index),'wav_files':len(waves),
        'b1_files':len(inventory),'eligible':len(eligible),'excluded':len(excluded),
        'exclusion_reasons':dict(collections.Counter(r['reason'] for r in excluded)),
        'families':len(members),'pilot_reserved_families':len(pilot_roots),
        'split_counts':{'/'.join(k):v for k,v in split_counts.items()},
        'long_qa_utterances':len(long_selection),'long_qa_max_seconds':max(r['duration'] for r in long_selection),
        'inventory_has_replacement_text':sum('\ufffd' in t for t in texts.values()),
        'raw_label_counts':dict(labels),'unique_unambiguous_family_split':True})
    print('Design audit done;',len(eligible),'eligible;',len(excluded),'excluded;',len(long_selection),'long QA records',flush=True)


if __name__=='__main__':main()
