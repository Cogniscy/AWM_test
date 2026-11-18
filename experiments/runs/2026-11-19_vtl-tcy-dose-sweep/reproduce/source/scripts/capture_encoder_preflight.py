"""Record actual GPU/checkpoint availability and legacy fixture comparison."""
import json
import argparse
import shutil
import subprocess
from pathlib import Path
import numpy as np
import torch
from research_common import ROOT,save_json,sha256,environment
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_encoder-preflight')
    args=parser.parse_args()
    run=args.run
    run.mkdir(parents=True,exist_ok=args.refresh)
    checkpoint=ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt'
    encoder=HubertSoftEncoder(str(checkpoint),'cuda')
    audio=read_wav(ROOT/'data/examples/ata1101.wav')
    z=encoder.encode(audio).vectors
    reference=np.load(ROOT/'data/examples/ata1101_no_av_embs.npy')
    norms=lambda x: np.linalg.norm(x,axis=1)
    normalized=z/np.maximum(norms(z)[:,None],1e-12)
    summary={'checkpoint':str(checkpoint.relative_to(ROOT)),'sha256':sha256(checkpoint),
        'origin':'https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt',
        'historical_identity':'not established; no historical full encoder hash available',
        'gpu':torch.cuda.get_device_name(),'cuda':torch.version.cuda,'torch':torch.__version__,
        'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'disk_free_bytes':shutil.disk_usage(ROOT).free,
        'fixture_shape':list(z.shape),'reference_shape':list(reference.shape),
        'max_absolute_error':float(np.max(np.abs(z-reference))),
        'mse':float(np.mean((z-reference)**2)),
        'l2_normalized_max_absolute_error':float(np.max(np.abs(normalized-reference))),
        'l2_normalized_mse':float(np.mean((normalized-reference)**2)),
        'output_norm_mean':float(norms(z).mean()),'reference_norm_mean':float(norms(reference).mean()),
        'finite':bool(np.isfinite(z).all()),'frozen':not any(p.requires_grad for p in encoder.model.parameters()),
        'legacy_reproduction':'raw vectors differ by normalization; use normalized comparison, not raw MSE, for fixture reproduction; this is one fixture, not full historical inference',
        'classifiers':{name:'absent in repository checkpoint directory' for name in ['VACXUXVEXO','RGCAIQYZHB']},
        'scope':'public checkpoint smoke and resource measurement; not predictor evaluation'}
    save_json(run/'results/summary.json',summary)
    save_json(run/'environment.json',environment())
    (run/'results/nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
