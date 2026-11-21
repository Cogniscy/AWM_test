"""Render paired continuous JD2 trajectories for the HuBERT H4 route test."""

import argparse
import ctypes as ct
import hashlib
import json
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, environment, save_json, sha256

ROUTES = {"AB": ("0", "A", "AB"), "BA": ("0", "B", "AB"),
          "AH": ("0", "A", "A"), "BH": ("0", "B", "B"), "HH": ("0", "0", "0")}


def render(vtl, seed, stages):
    runtime = ct.CDLL("ucrtbase.dll")
    runtime.srand.argtypes = [ct.c_uint]
    runtime.srand.restype = None
    runtime.srand(seed)
    vtl.check(vtl.dll.vtlResetTractSynthesis())
    _, q, g = stages[0]
    vtl.check(vtl.dll.vtlSynthesisAddTract(0, (ct.c_double * 1)(), vtl.T(*q), vtl.G(*g)))
    pieces = []
    for count, q, g in stages[1:]:
        out = (ct.c_double * count)()
        vtl.check(vtl.dll.vtlSynthesisAddTract(count, out, vtl.T(*q), vtl.G(*g)))
        pieces.append(np.asarray(out))
    samples = .85 * np.concatenate(pieces)
    if not np.isfinite(samples).all() or abs(samples).max() >= 1:
        raise ValueError("VTL PCM outside the fixed gain range")
    return (samples * 32767).astype("<i2")


def reference_poses(vtl, source, target, family, rng, fraction, require_closure):
    q0, q1 = [np.array([e["pose"][k] for k in vtl.names]) for e in (source, target)]
    g0, g1 = [np.array([e["glottis"][k] for k in vtl.glottis_names]) for e in (source, target)]
    low, high = np.asarray(vtl.minimum), np.asarray(vtl.maximum)
    scale = np.minimum(np.minimum(q0, q1)-low, high-np.maximum(q0, q1))
    scale = np.clip(scale, 0, fraction*(high-low))
    for key in ("TRX", "TRY", "VS", "VO"):
        scale[vtl.names.index(key)] = 0
    use_a = np.array([k in family["a_tract"] for k in vtl.names])
    for _ in range(128):
        offset = rng.uniform(-1, 1, len(q0))*scale
        a, b = q0+offset, q1+offset
        q = {"0": a, "A": np.where(use_a, b, a), "B": np.where(use_a, a, b), "AB": b}
        tube = {key: vtl.tube(value) for key, value in q.items()}
        floor = {key: min(t["areas_cm2"]) <= .00010001 for key, t in tube.items()}
        if require_closure and not (floor["0"] and floor["AB"]):
            continue
        return {key: (value, g1 if "B" in key else g0) for key, value in q.items()}, tube
    raise ValueError("No in-range basis with the registered closure")


def stages_for(vtl, states, carrier, sequence, d):
    ramp, intro, transition, hold, final = (int(vtl.sr*d[k]) for k in
                                          ("ramp", "carrier", "transition", "hold", "final_hold"))
    q, g = carrier
    muted = g.copy()
    muted[vtl.glottis_names.index("pressure")] = 0
    start = [(0, q, muted), (ramp, q, g), (intro, q, g)]
    q0, g0 = states["0"]
    start += [(transition, q0, g0), (hold, q0, g0)]
    for key, dur in zip(sequence[1:], (hold, final), strict=True):
        q, g = states[key]
        start += [(transition, q, g), (dur, q, g)]
    starts = [ramp+intro+transition, ramp+intro+hold+2*transition, ramp+intro+2*hold+3*transition]
    return start, [x/vtl.sr for x in starts]


def render_chunk(job):
    name, split, part, seed, offset, count, cfg, targets, output, routes = job
    route_cfg = cfg["families"][name]
    source, target = (targets[route_cfg[key]] for key in ("source", "target"))
    vtl = VocalTractLab(ROOT / cfg["audio_model"])
    rng = np.random.default_rng(seed)
    rows = []
    try:
        g = np.array([targets["a0"]["glottis"][key] for key in vtl.glottis_names])
        carrier = (np.array([targets["a0"]["pose"][key] for key in vtl.names]), g)
        for i in range(offset, offset+count):
            poses, tube = reference_poses(vtl, source, target, route_cfg, rng,
                                         cfg["perturbation_fraction"], name in ("pk", "tn"))
            basis = f"{split}-{name}-{i:03}"
            for noise in part["noise"]:
                for route, states in routes.items():
                    stages, starts = stages_for(vtl, poses, carrier, states, cfg["durations_s"])
                    x = render(vtl, noise, stages)
                    digest = hashlib.sha256(x.tobytes()).hexdigest()
                    if i == offset and route in ("AB", "BA", "HA"):
                        if not np.array_equal(x, render(vtl, noise, stages)):
                            raise ValueError(f"VTL repeat differs for {basis}, {route}")
                    gen = f"{basis}-{noise}-{route}"
                    wav = output / (gen+".wav")
                    with wave.open(str(wav), "wb") as f:
                        f.setparams((1, 2, vtl.sr, 0, "NONE", None))
                        f.writeframes(x.tobytes())
                    geom = [dict(tract=poses[s][0].tolist(), glottis=poses[s][1].tolist(),
                                 min_area=min(tube[s]["areas_cm2"]), velum=tube[s]["velum_cm2"],
                                 f2=vtl.resonance(poses[s][0], 2) if name == "iu" else None)
                            for s in states]
                    rows.append(dict(id=gen, basis=basis, family=name, noise=noise, route=route,
                                     states=states, starts=starts, geom=geom, pcm_sha256=digest,
                                     wav_sha256=sha256(wav)))
        return rows
    finally:
        vtl.close()


def synthesize(config, split, output, workers, routes=ROUTES):
    cfg = json.loads(config.read_bytes())
    targets = json.loads((ROOT / cfg["targets"]).read_bytes())
    part = cfg["splits"][split]
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for f, name in enumerate(cfg["families"]):
        for start in range(0, part["bases"], 6):
            seed = part["seed"]+1000*f+start
            jobs.append((name, split, part, seed, start, min(6, part["bases"]-start), cfg, targets, output, routes))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(render_chunk, jobs):
            rows.extend(chunk)
            print(split, len(rows), "WAV", flush=True)
    save_json(output / "states.json", rows)
    save_json(output / "provenance.json", dict(environment=environment(), config_sha256=sha256(config),
                                              states_sha256=sha256(output / "states.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "cal", "test"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--late-a", action="store_true", help="Render only hold-then-A, with the same bases and noise")
    args = parser.parse_args()
    synthesize(args.config, args.split, args.output, args.workers,
               {"HA": ("0", "0", "A")} if args.late_a else ROUTES)
