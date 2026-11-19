"""Encode and hash a reproducible VTL development training panel."""
import hashlib
import json
import sys
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "scripts"))
from calibrate_vtl_observer import encode
from research_common import save_json, sha256


def main():
    panel = REPO / "local-data/h4-atlas-development"
    protocol = json.loads((panel/"protocol.json").read_bytes())
    records = panel/"run"
    states = json.loads((records/"results/states.json").read_bytes())
    raw = json.loads((records/"results/summary.json").read_bytes())
    assert not protocol["final_test_generated"] and not raw["final_test_generated"]
    assert len(states) == raw["states_retained"] == raw["shuffled_pcm_exact"]
    assert len({s["id"] for s in states}) == len(states)
    bases = {tuple(s["q"]) for s in states if s["flags"] == [0,0,0]}
    noises = {s["noise_seed"] for s in states}
    assert len(bases) == 72 and noises == {240107,240109}
    coverage = Counter((s["category"], "".join(map(str,s["flags"]))) for s in states)
    for vowel in "aiu":
        for flag in ("000", "100", "010", "110", "020"):
            assert coverage[vowel,flag] == 48
        assert coverage[vowel,"200"] == (48 if vowel in "ai" else 0)
    prior_panels = ["vtl-signed-tcy-validation","vtl-tcy-replication",
                    "vtl-source-spectrum","hubert-observer"]
    for suffix in prior_panels:
        old = REPO/"experiments/runs"/("2026-11-19_"+suffix)/"results/states.json"
        prior = json.loads(old.read_bytes())
        assert bases.isdisjoint(tuple(s["q"]) for s in prior if s["flags"] == [0,0,0])
        assert noises.isdisjoint(s["noise_seed"] for s in prior)
    model = REPO/"local-models/hubert-soft/hubert-soft-0d54a1f4.pt"
    model_hash = sha256(model)
    expected = "e82e7d079df05fe3aa535f6f7d42d309bdae1d2a53324e2b2386c56721f4f649"
    assert model_hash == expected
    z = encode(states,panel/"wav",model,"cuda").astype(np.float32)
    assert z.shape == (len(states),256) and np.isfinite(z).all()
    np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.,rtol=1e-5,atol=1e-6)
    features = panel/"features"
    features.mkdir(exist_ok=False)
    np.savez(features/"embeddings.npz",ids=[s["id"] for s in states],z=z)
    manifest = "\n".join(s["id"]+" "+s["wav_sha256"]+" "+s["pcm_sha256"] for s in states)+"\n"
    checks = dict(panel_role="development observer training", protocol=protocol,
                  counts={v:{k:c for (vowel,k),c in sorted(coverage.items()) if vowel==v} for v in "aiu"},
                  exact_base_and_noise_disjoint_against=prior_panels,
                  protocol_sha256=sha256(panel/"protocol.json"),
                  state_manifest_sha256=sha256(records/"results/states.json"),
                  base_manifest_sha256=sha256(records/"results/bases.json"),
                  paired_effects_sha256=sha256(records/"tables/paired_effects.csv"),
                  ordered_wav_pcm_hashes_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                  embeddings_npz_sha256=sha256(features/"embeddings.npz"),
                  z_f32_sha256=hashlib.sha256(z.astype("<f4").tobytes()).hexdigest(),
                  generator_sha256=sha256(REPO/"scripts/build_vtl_calibration.py"),
                  encoder_function_file_sha256=sha256(REPO/"scripts/calibrate_vtl_observer.py"),
                  frozen_weights_sha256=model_hash, synthesis=raw)
    save_json(panel/"digest.json",checks)
    retained = panel/"retained"
    retained.mkdir(exist_ok=True)
    for source in (panel/"protocol.json",panel/"commands.txt",panel/"encode_atlas.py",panel/"atlas_notes.md",
                   panel/"digest.json",records/"results/summary.json",records/"results/exclusions.json"):
        if source.is_file():
            shutil.copyfile(source,retained/source.name)
    shutil.copyfile(records/"tables/paired_effects.csv",retained/"paired_effects.csv")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    main()
