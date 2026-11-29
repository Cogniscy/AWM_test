"""Generate source-only and interventional panels for the JD2 atomic benchmark."""

import argparse
import atexit
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, save_json, sha256

CONFIG = ROOT / "configs/h4_atomic_intervention_v1.json"
CACHE = ROOT / "local-data/h4-atomic-intervention"
ORIGIN = (0, 0)
WORKER_VTL = None


def open_worker(cfg):
    global WORKER_VTL
    WORKER_VTL = VocalTractLab(ROOT / cfg["api"], cfg["speaker"])
    atexit.register(WORKER_VTL.close)

def read_json(path):
    return json.loads(path.read_bytes())


def read_protocol(path):
    value = read_json(path)
    base = value.pop("base", None)
    return {**read_json(ROOT/base), **value} if base else value


def protocol_digest(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def physical_f2(vtl, q):
    return vtl.resonance(q, order=2, fft_size=4096)


def grid(cfg, split):
    if split in {"train", "dev"}:
        paths = [(t, 0) for t in cfg["training_doses"][0]] + [(0, l) for l in cfg["training_doses"][1]]
    else:
        paths = [(r["tcy"], r["lp"]) for r in cfg["routes"]]
        paths += [(t, 0) for t, _ in paths] + [(0, l) for _, l in paths]
    return sorted({ORIGIN, *paths})


def aperture(vtl, q, cfg):
    if (q < np.asarray(vtl.minimum)).any() or (q > np.asarray(vtl.maximum)).any():
        raise ValueError("coordinate outside JD2 bounds")
    area = min(vtl.tube(q)["areas_cm2"])
    if not np.isfinite(area) or area < cfg["minimum_area_cm2"]:
        raise ValueError("tube aperture below limit")
    return area


def perturb(vtl, cfg, q, doses):
    coords = [vtl.names.index(p) for p in cfg["actions"]]
    step = (np.asarray(vtl.maximum) - np.asarray(vtl.minimum))[coords] / 100
    shifted = q.copy()
    shifted[coords] += step * doses
    return shifted


def response(vtl, cfg, q):
    h = cfg["probe_dose"]
    g = {ORIGIN: physical_f2(vtl, q)}
    for t, l in itertools.product((-h, 0, h), repeat=2):
        if (t, l) == ORIGIN:
            continue
        probe = perturb(vtl, cfg, q, (t, l))
        aperture(vtl, probe, cfg)
        g[t, l] = physical_f2(vtl, probe)
    center = g[ORIGIN]
    return [(g[h, 0] - g[-h, 0]) / (2*h), (g[0, h] - g[0, -h]) / (2*h),
            (g[h, 0] + g[-h, 0] - 2*center) / h**2, (g[0, h] + g[0, -h] - 2*center) / h**2,
            (g[h, h] - g[h, -h] - g[-h, h] + g[-h, -h]) / (4*h**2)]


def tube_reference(vtl, cfg, q):
    area = aperture(vtl, q, cfg)
    f2 = physical_f2(vtl, q)
    # Verify that the same local maximum is stable under refinement of the FFT grid.
    difference = abs(f2 - vtl.resonance(q, order=2, fft_size=8192))
    if difference > cfg["physical_floor_hz"]:
        raise ValueError("second resonance unstable under FFT refinement")
    return f2, area, difference


def sound(vtl, cfg, q, seed):
    wave = vtl.synthesize(q, c_seed=seed)
    count = round(vtl.sr * cfg["source_window_ms"] / 1000)
    end = round(vtl.sr * cfg["source_window_end_s"])
    excerpt = wave[end-count:end]
    target = round(cfg["source_sample_rate"] * cfg["source_window_ms"] / 1000)
    if len(excerpt) != count or max(abs(excerpt)) >= 1:
        raise ValueError("source extent or clipping")
    # Truncate the spectrum at the shared Nyquist frequency before downsampling.
    spectrum = np.fft.rfft(excerpt)[:target//2+1].copy()
    if target % 2 == 0:
        spectrum[-1] = 2*spectrum[-1].real
    samples = np.fft.irfft(spectrum, n=target) * (target/count)
    if max(abs(samples)) >= 1 or np.sqrt(np.mean(samples*samples)) <= 1e-5:
        raise ValueError("unstable PCM range")
    return np.rint(samples*32767).astype("<i2")


def acoustic(samples, cfg):
    import parselmouth

    sr = cfg["source_sample_rate"]
    signal = samples.astype(float) / 32767
    src = parselmouth.Sound(signal, sampling_frequency=sr)
    centers = np.linspace(.026, .114, 5)
    pitch = src.to_pitch_ac(time_step=.005, pitch_floor=65, pitch_ceiling=500)
    f0 = np.interp(centers, pitch.xs(), pitch.selected_array["frequency"])
    if np.any(f0 <= 0):
        raise ValueError("unvoiced source window")
    f0 = 12*np.log2(f0/100)
    formants = []
    for ceiling in cfg["formant_ceilings"]:
        burg = src.to_formant_burg(time_step=.005, max_number_of_formants=5,
                                   maximum_formant=ceiling, window_length=.025)
        formants.append([burg.get_value_at_time(k, t) for t in centers for k in (1, 2, 3)])
    tracks = np.asarray(formants[0]).reshape(5, 3)
    alternate = np.asarray(formants[1]).reshape(5, 3)
    if not np.isfinite([tracks, alternate]).all():
        raise ValueError("nonfinite formant track")
    half = int(.025*sr)//2
    frames = np.array([signal[int(t*sr)-half:int(t*sr)+half] for t in centers])
    power = abs(np.fft.rfft(frames*np.hanning(frames.shape[-1]), n=512))**2
    frequencies = np.fft.rfftfreq(512, 1/sr)
    mel = 2595*np.log10(1+frequencies/700)
    borders = np.linspace(2595*np.log10(1+60/700), mel[-1], 42)
    ramp = (mel[:, None]-borders[:-1])/np.diff(borders)
    filters = np.maximum(0, np.minimum(ramp[:, :-1], 1-ramp[:, 1:]))
    spectrum = np.log(np.maximum(power @ filters, 1e-9))
    medians = np.r_[np.median(f0), np.median(tracks, axis=0)]
    return np.r_[np.column_stack([f0, tracks]).reshape(-1), spectrum.ravel()], medians, alternate


def candidates(vtl, cfg, area, category, rng):
    low, high = map(np.asarray, (vtl.minimum, vtl.maximum))
    anchors = np.stack([vtl.shape(c) for c in cfg["categories"]])
    concentration = np.ones(len(anchors))
    concentration[category] = 12
    center = rng.dirichlet(concentration) @ anchors
    spread = np.zeros(len(low))
    for name, pct in cfg["local_variation_pct"].items():
        spread[vtl.names.index(name)] = pct / 100
    rooms = np.full(len(low), .0001)
    for name, ds in zip(cfg["actions"], cfg["training_doses"], strict=True):
        rooms[vtl.names.index(name)] = (max(abs(np.asarray(ds))) + cfg["probe_dose"] + .1) / 100
    for _ in range(area):
        q = center + rng.normal(0, .8, len(low)).clip(-1.5, 1.5)*spread*(high-low)
        yield q.clip(low+rooms*(high-low), high-rooms*(high-low))


def distance(one, two):
    return float(np.sqrt(np.mean((one-two)**2)))


def pick_pair(rows, cfg, rng):
    choices = []
    reasons = dict(pairs=0, pcm=0, formant=0, pitch=0, spectrum=0, repeat=0)
    for i, j in itertools.combinations(range(len(rows)), 2):
        one, two = rows[i], rows[j]
        reasons["pairs"] += 1
        if any(np.array_equal(a, b) for a, b in zip(one["audio"], two["audio"], strict=True)):
            reasons["pcm"] += 1
            continue
        difference = abs(one["medians"]-two["medians"])
        if np.max(difference[:, 1:3]) > cfg["match_formant_hz"]:
            reasons["formant"] += 1
            continue
        if np.max(difference[:, 0]) > cfg["match_pitch_st"]:
            reasons["pitch"] += 1
            continue
        a, b = one["x"][:, 20:], two["x"][:, 20:]
        gap = max(distance(a[0], b[0]), distance(a[1], b[1]))
        if gap > cfg["match_spectral_rms"]:
            reasons["spectrum"] += 1
            continue
        if gap <= cfg["match_repeat_ratio"]*max(distance(*a), distance(*b)):
            reasons["repeat"] += 1
            continue
        score = gap/cfg["match_spectral_rms"] + np.mean(difference[:, 1:3])/cfg["match_formant_hz"]
        diversity = float(np.linalg.norm(one["normalized_q"]-two["normalized_q"]))
        priority = -diversity if cfg.get("match_priority") == "geometry" else score
        choices.append((priority, score, i, j, gap, float(np.max(difference[:,2])), diversity))
    if not choices:
        return None, reasons
    _, score, i, j, spectral, f2, diversity = min(choices)
    if rng.integers(2):
        i, j = j, i
    return dict(i=i, j=j, score=score, spectral=spectral, source_f2_gap=f2, geometry_gap=diversity), reasons


def make_sources(job):
    cfg, split, c, block = job
    plan = cfg["splits"][split]
    rng = np.random.default_rng([plan["seed"], c, block])
    # Unique across registered phases and blocks, paired within each physical intervention.
    seed = (plan["seed"]-291900)*100000 + c*10000 + block*2
    seeds = (seed, seed+1)
    vtl = WORKER_VTL
    span = np.asarray(vtl.maximum)-np.asarray(vtl.minimum)
    rows, rejects = [], {}
    for pos, q in enumerate(candidates(vtl, cfg, plan["candidates"], c, rng)):
        try:
            aperture(vtl, q, cfg)
            audio = np.stack([sound(vtl, cfg, q, s) for s in seeds])
            measured = [acoustic(x, cfg) for x in audio]
        except ValueError as error:
            key = str(error)
            rejects[key] = rejects.get(key, 0)+1
            continue
        rows.append(dict(pos=pos, q=q, normalized_q=q/span, audio=audio, x=np.stack([y[0] for y in measured]),
                         medians=np.stack([y[1] for y in measured])))
    match, search = pick_pair(rows, cfg, rng)
    keep = {0} if rows else set()
    if match:
        keep.update((match["i"], match["j"]))
    ordered = sorted(keep)
    chosen = [rows[i] for i in ordered]
    if match:
        match.update(i=ordered.index(match["i"]), j=ordered.index(match["j"]))
    return dict(category=cfg["categories"][c], block=block, seeds=seeds, rows=chosen, match=match,
                candidate_count=plan["candidates"], valid_count=len(rows), rejects=rejects, search=search)



def make_targets(job):
    cfg, coordinates, q, seeds, end_audio = job
    vtl = WORKER_VTL
    out = []
    for doses in coordinates:
        try:
            pose = perturb(vtl, cfg, q, doses)
            if all(doses):
                t, l = doses
                forward = perturb(vtl,cfg,perturb(vtl,cfg,q,(t,0)),(0,l))
                reverse = perturb(vtl,cfg,perturb(vtl,cfg,q,(0,l)),(t,0))
                np.testing.assert_array_equal(forward, reverse)
                np.testing.assert_array_equal(pose, forward)
            f2, area, repeat = tube_reference(vtl, cfg, pose)
        except ValueError as error:
            out.append(dict(error=str(error)))
            continue
        rates = None
        if end_audio and doses != ORIGIN and not all(doses):
            try:
                rates = response(vtl, cfg, pose)
            except ValueError:
                pass
        row = dict(f2=f2, area=area, fft_error=repeat, reaction=rates)
        if end_audio and doses != ORIGIN and (not all(doses) or cfg.get("emit_joint_audio",True)):
            try:
                audio = np.stack([sound(vtl, cfg, pose, s) for s in seeds])
                measured = [acoustic(x, cfg) for x in audio]
                row.update(audio=audio, x=np.stack([r[0] for r in measured]),
                           acoustic_f2=[float(r[1][2]) for r in measured],
                           acoustic_f2_alternate=[float(np.median(r[2][:, 1])) for r in measured])
            except ValueError as error:
                row["audio_error"] = str(error)
        if doses == ORIGIN:
            row["repeat_pcm_sha256"] = [hashlib.sha256(sound(vtl, cfg, pose, s).tobytes()).hexdigest()
                                        for s in seeds]
        out.append(row)
    return out



def source_panel(cfg, split, folder, workers):
    if (folder/"sources.json").exists():
        raise FileExistsError("Source panel already fixed")
    plan = cfg["splits"][split]
    jobs = ((cfg, split, c, b) for c in range(len(cfg["categories"])) for b in range(plan["blocks"]))
    records, blocks, audio, feature, medians, reaction = [], [], [], [], [], []
    vtl = VocalTractLab(ROOT / cfg["api"], cfg["speaker"])
    try:
        with ProcessPoolExecutor(workers, initializer=open_worker, initargs=(cfg,)) as pool:
            for block in pool.map(make_sources, jobs, chunksize=2):
                rows = block.pop("rows")
                block["first"] = len(records)
                if block["match"]:
                    for key in ("i", "j"):
                        block["match"][key] += len(records)
                for row in rows:
                    waveform = row["audio"]
                    records.append(dict(id=f'{split}-{block["category"]}-{block["block"]:03}-{row["pos"]:02}',
                                        q=row["q"].tolist(), block=block["block"], category=block["category"],
                                        seeds=block["seeds"],
                                        pcm_sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in waveform]))
                    audio.append(waveform)
                    feature.append(row["x"])
                    medians.append(row["medians"])
                    try:
                        reaction.append(response(vtl, cfg, row["q"]))
                    except ValueError:
                        reaction.append([np.nan]*5)
                block["n"] = len(rows)
                blocks.append(block)
                if len(blocks)%24 == 0:
                    print(split, "source blocks", len(blocks), flush=True)
    finally:
        vtl.close()
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"sources.npz", audio=audio, acoustic=feature, medians=medians, reaction=reaction)
    save_json(folder/"sources.json", dict(records=records, blocks=blocks, arrays=sha256(folder/"sources.npz"),
              vtl={p:sha256(ROOT/cfg["api"]/p) for p in ("VocalTractLabApi.dll", cfg["speaker"])}))


def target_panel(cfg, split, folder, workers):
    if (folder/"targets.json").exists():
        raise FileExistsError("Target panel already generated")
    if split == "test":
        lock = read_json(folder/"prediction_lock.json")
        if lock["protocol_sha256"] != protocol_digest(cfg):
            raise ValueError("Held-target generator received a different protocol")
        if not all(sha256(folder/name) == digest for name, digest in lock["files"].items()):
            raise ValueError("Closed-test predictions have changed")
    src = read_json(folder/"sources.json")
    if sha256(folder/"sources.npz") != src["arrays"]:
        raise ValueError("Source panel changed")
    coordinates = grid(cfg, split)
    focal = {b["first"] for b in src["blocks"] if b["n"]}
    jobs = ((cfg, coordinates, np.asarray(r["q"]), r["seeds"],
             split=="train" or (split=="test" and i in focal))
            for i,r in enumerate(src["records"]))
    shape = (len(src["records"]), len(coordinates))
    with np.load(folder/"sources.npz") as raw:
        source_audio, source_x, source_reaction = raw["audio"], raw["acoustic"], raw["reaction"]
    waves = np.zeros(shape + source_audio.shape[1:], np.int16)
    x = np.full(shape + source_x.shape[1:], np.nan)
    r = np.full(shape + (5,), np.nan)
    y = np.full(shape, np.nan)
    origin = coordinates.index(ORIGIN)
    failures, physics = [], []
    with ProcessPoolExecutor(workers, initializer=open_worker, initargs=(cfg,)) as pool:
        for i, states in enumerate(pool.map(make_targets, jobs, chunksize=2)):
            for j, row in enumerate(states):
                info = dict(source=src["records"][i]["id"], tcy=coordinates[j][0], lp=coordinates[j][1])
                if "error" in row:
                    failures.append(dict(**info, reason=row["error"]))
                    continue
                y[i,j] = row["f2"]
                if row["reaction"] is not None:
                    r[i,j] = row["reaction"]
                if j == origin:
                    if row["repeat_pcm_sha256"] != src["records"][i]["pcm_sha256"]:
                        raise ValueError("Same-seed PCM reproducibility failed")
                    waves[i,j], x[i,j] = source_audio[i], source_x[i]
                    r[i,j] = source_reaction[i]
                if "audio" in row:
                    waves[i,j], x[i,j] = row["audio"], row["x"]
                elif "audio_error" in row:
                    failures.append(dict(**info, reason=row["audio_error"]))
                physics.append(dict(**info, f2_hz=row["f2"], fft_error_hz=row["fft_error"],
                                    tube_min_cm2=row["area"], acoustic_f2=row.get("acoustic_f2", ""),
                                    acoustic_f2_alternate=row.get("acoustic_f2_alternate", "")))
            if (i+1)%96 == 0:
                print(split, "target sources", i+1, "/", shape[0], flush=True)
    np.savez_compressed(folder/"targets.npz", dose=coordinates, f2=y, audio=waves, acoustic=x, reaction=r)
    save_json(folder/"targets.json", dict(arrays=sha256(folder/"targets.npz"),
              source_sha256=sha256(folder/"sources.json"), physics=physics, failures=failures))


def panels():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("sources", "targets"))
    parser.add_argument("split")
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = read_protocol(args.protocol)
    function = source_panel if args.phase == "sources" else target_panel
    function(cfg, args.split, args.cache/args.split, args.workers)


if __name__ == "__main__":
    panels()
