"""Export the exact pretrained ContentVec L0 subgraph and verify parity."""

import numpy as np
import torch

from phoneme_embeddings.encoders.contentvec import ContentVecEncoder
from research_common import ROOT, save_json, sha256

DEST = ROOT/"local-data/h4-atomic-intervention/l0-export"
REFERENCE = ROOT/"local-data/h4-contentvec-route-export-v2/crop.npz"
CHECKPOINT = ROOT/"weights/contentvec_768_l12/checkpoint_best_legacy_500.pt"


class ConvLayerZero(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.convolutions = model.feature_extractor
        self.norm = model.layer_norm
        self.projection = model.post_extract_proj

    def forward(self, audio):
        return self.projection(self.norm(self.convolutions(audio).transpose(1,2)))


def main():
    torch.set_num_threads(2)
    encoder = ContentVecEncoder(CHECKPOINT, layer=0, project=False)
    l0 = ConvLayerZero(encoder.model).eval()
    DEST.mkdir(parents=True,exist_ok=True)
    path = DEST/"crop_l0.pt"
    with np.load(REFERENCE) as reference, torch.inference_mode():
        probe = torch.from_numpy(reference["source"][:2])
        expected = torch.from_numpy(reference["l0"][:2])
        torch.testing.assert_close(l0(probe),expected,atol=2e-5,rtol=2e-5)
        trace = torch.jit.trace(l0,probe)
        trace.save(str(path))
        error = float((trace(probe)-expected).abs().max())
        np.savez(DEST/"parity.npz",source=probe.numpy(),frames=expected.numpy())
    save_json(DEST/"export.json",dict(sha256=sha256(path),checkpoint=sha256(CHECKPOINT),
              reference=sha256(REFERENCE),parity=sha256(DEST/"parity.npz"),
              parity_max_abs=error,window=probe.shape[-1]))
    print("ContentVec L0 exact subgraph parity",error,flush=True)


if __name__=="__main__":
    main()
