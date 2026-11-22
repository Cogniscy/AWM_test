"""Generate a crossed [aCa] voicing panel in JD2 and test additive MFCC transfer."""

import argparse
import hashlib
import json
import wave
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_articulatory_routes import larynx_profiles, write_table
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, artifact_inventory, environment, save_json, sha256, utc_now
from synthesize_h4_hubert_routes import render

PLACES = (("ata", "ada", "t"), ("apa", "aba", "p"))
WINDOWS = {"main": tuple(range(-45, 46, 10)), "closure": (-45, -35, -25),
           "release": (-15, -5, 5, 15), "after_release": (25, 35, 45),
           "matched_vowel": (80, 90, 100, 110, 120)}
VIEWS = ("main", "main_c0", "closure", "release", "after_release", "matched_vowel")


def config_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_vtl(cfg):
    root = ROOT / cfg["vtl_directory"]
    if sha256(root / "JD2.speaker") != cfg["speaker_sha256"] or sha256(root / "VocalTractLabApi.dll") != cfg["dll_sha256"]:
        raise ValueError("The registered JD2 speaker or VTL DLL has changed")
    return root


def render_block(job):
    cfg, split, indices, folder = job
    root = ROOT / cfg["vtl_directory"]
    vtl = VocalTractLab(root)
    try:
        return render_bases(vtl, root, cfg, split, indices, folder)
    finally:
        vtl.close()


def render_bases(vtl, root, cfg, split, indices, folder):
    recipes = json.loads((ROOT / cfg["tract_recipes"]).read_bytes())
    names, _, profiles = larynx_profiles(ET.parse(root / "JD2.speaker"),
                                         {"fixed_glottal": ["f0", "pressure"], "larynx": cfg["larynx"]})
    if names != vtl.glottis_names:
        raise ValueError("Glottis control order differs from the speaker file")

    def tract(label):
        q = vtl.shape(recipes["targets"][label]["pose"])
        q[vtl.names.index("VO")] = recipes["oral_velum"]
        return q

    a = tract("a0")
    constrictions = {phoneme: tract(phoneme) for _, _, phoneme in PLACES}
    for phoneme, q in constrictions.items():
        if min(vtl.tube(q)["areas_cm2"]) > .00010001:
            raise ValueError(f"JD2 target for {phoneme} is missing a complete oral closure")

    def samples(ms):
        return round(ms * vtl.sr / 1000)

    dur = {key: samples(value) for key, value in cfg["timing_ms"].items()}
    dataset_seed = cfg["splits"][split][1]
    records = []
    for index in indices:
        rng = np.random.default_rng(np.random.SeedSequence([dataset_seed, index]))
        f0 = float(rng.uniform(*cfg["pitch_hz"]))
        pressure = float(rng.uniform(*cfg["pressure_dpa"]))
        closure = samples(rng.uniform(*cfg["closure_ms"]))
        glottis = {key: np.array([profile[name] for name in names]) for key, profile in profiles.items()}
        for g in glottis.values():
            g[names.index("f0")] = f0
            g[names.index("pressure")] = pressure
        v = glottis["vowel"]
        muted = v.copy()
        muted[names.index("pressure")] = 0
        release = dur["ramp"] + dur["lead_a"] + dur["close"] + closure + dur["open"] // 2
        for rep in range(cfg["replicates"]):
            seed = int(rng.integers(1, 2**31-1))
            common_prefix = None
            for voiceless, voiced, place in PLACES:
                q = constrictions[place]
                for label, mode in ((voiceless, "voiceless"), (voiced, "voiced")):
                    g = glottis[mode]
                    stages = [(0, a, muted), (dur["ramp"], a, v), (dur["lead_a"], a, v),
                              (dur["close"], q, g), (closure, q, g), (dur["open"], a, g),
                              (dur["return_larynx"], a, v), (dur["tail_a"], a, v)]
                    pcm = render(vtl, seed, stages)
                    if split == "development" and index == 0 and rep == 0 and not np.array_equal(pcm, render(vtl, seed, stages)):
                        raise ValueError(f"Same-seed render differs for {label}")
                    prefix = pcm[:dur["ramp"] + dur["lead_a"]].tobytes()
                    if common_prefix is not None and prefix != common_prefix:
                        raise ValueError(f"The matching vowel before the command differs for {label}")
                    common_prefix = prefix
                    uid = f"{split}-{index:03d}-{rep}-{label}"
                    path = folder / f"{uid}.wav"
                    with wave.open(str(path), "wb") as stream:
                        stream.setparams((1, 2, vtl.sr, len(pcm), "NONE", None))
                        stream.writeframes(pcm.tobytes())
                    records.append(dict(id=uid, label=label, basis=index, replicate=rep, noise_seed=seed,
                                        f0_hz=f0, pressure_dpa=pressure, closure_samples=closure,
                                        sample_rate=vtl.sr, release_sample=release, wav_sha256=sha256(path)))
    return records


def synthesize(config, split, folder, workers):
    cfg = json.loads(config.read_bytes())
    verify_vtl(cfg)
    folder.mkdir(parents=True, exist_ok=False)
    count = cfg["splits"][split][0]
    jobs = [(cfg, split, range(start, min(start+6, count)), folder) for start in range(0, count, 6)]
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(render_block, jobs):
            records.extend(result)
            print(split, len(records), "/", count*cfg["replicates"]*4, "WAV", flush=True)
    save_json(folder / "waveforms.json", dict(config_sha256=config_digest(config), records=records))


class Mfcc:
    def __init__(self, sr, cfg):
        self.sr = sr
        self.width = round(sr * cfg["frame_ms"] / 1000)
        self.window = np.hanning(self.width)
        self.fft = cfg["fft"]
        self.floor = cfg["floor_power"]
        freq = np.fft.rfftfreq(self.fft, 1/sr)
        self.voicing_band = (freq >= 70) & (freq <= 550)
        n = cfg["mel_filters"]
        edge_mel = 2595 * np.log10(1 + np.array([cfg["low_hz"], cfg["high_hz"]])/700)
        cuts = 700 * (10**(np.linspace(*edge_mel, n+2)/2595) - 1)
        slopes = (freq[:, None] - cuts[:-1]) / np.diff(cuts)
        self.filters = np.maximum(0, np.minimum(slopes[:, :-1], 1 - slopes[:, 1:]))
        self.cosine = np.sqrt(2/n) * np.cos(np.pi/n * (np.arange(n)[:, None]+.5) * np.arange(13))
        self.cosine[:, 0] /= np.sqrt(2)

    def feature(self, signal, centers):
        starts = centers.astype(int) - self.width//2
        if starts.min() < 0 or starts.max() + self.width > len(signal):
            raise ValueError("Analysis window is outside the WAV")
        x = signal[starts[:, None] + np.arange(self.width)] * self.window
        power = np.abs(np.fft.rfft(x, n=self.fft) / self.window.sum())**2
        coefficients = np.log(np.maximum(power @ self.filters, self.floor)) @ self.cosine
        db = 10*np.log10(np.maximum(power[:, self.voicing_band].sum(axis=1), self.floor))
        return coefficients.mean(0), float(np.median(db))

    def periodicity(self, signal, centers, f0):
        starts = centers - self.width//2
        windows = signal[starts[:, None] + np.arange(self.width)].astype(np.float64)
        windows -= windows.mean(axis=1, keepdims=True)
        lags = range(round(self.sr/(1.12*f0)), round(self.sr/(.88*f0))+1)
        correlation = []
        for lag in lags:
            a, b = windows[:, :-lag], windows[:, lag:]
            denominator = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
            correlation.append((a*b).sum(axis=1)/np.maximum(denominator, 1e-18))
        return float(np.median(np.max(correlation, axis=0)))


def collect(config, folder, split):
    cfg = json.loads(config.read_bytes())
    source = json.loads((folder / "waveforms.json").read_bytes())
    if source["config_sha256"] != config_digest(config):
        raise ValueError("The WAV split was synthesized using another configuration")
    records = source["records"]
    rate = records[0]["sample_rate"]
    mfcc = Mfcc(rate, cfg["mfcc"])
    count = cfg["splits"][split][0]
    shape = (count, cfg["replicates"], 4)
    vectors = np.empty((*shape, len(VIEWS), 13))
    closure_acoustic = np.empty((*shape, 2))
    labels = [label for pair in PLACES for label in pair[:2]]
    seen = set()
    for row in records:
        path = folder / f'{row["id"]}.wav'
        if sha256(path) != row["wav_sha256"]:
            raise ValueError(f"WAV digest changed for {path}")
        wav = read_wav(path)
        if wav.sample_rate != rate or wav.samples.shape[1] != 1:
            raise ValueError(f"Unexpected WAV format in {path}")
        index = (row["basis"], row["replicate"], labels.index(row["label"]))
        if index in seen:
            raise ValueError(f"Duplicate synthetic state {index}")
        seen.add(index)
        for i, name in enumerate(VIEWS):
            window = WINDOWS["main" if name == "main_c0" else name]
            offset = np.rint(np.array(window)*rate/1000).astype(int)
            if name != "matched_vowel":
                offset += row["release_sample"]
            features, db = mfcc.feature(wav.samples[:, 0], offset)
            vectors[index + (i,)] = features
            if name == "closure":
                closure_acoustic[index] = (db, mfcc.periodicity(wav.samples[:, 0], offset, row["f0_hz"]))
    if len(seen) != np.prod(shape) or not np.isfinite(vectors).all():
        raise ValueError("Incomplete or invalid MFCC panel")
    return cfg, vectors, closure_acoustic, records


def audit(config, folder, split):
    cfg, _, acoustic, _ = collect(config, folder, split)
    band = acoustic[..., 0]
    effects = band[..., 1::2] - band[..., ::2]
    for (_, _, phone), values in zip(PLACES, effects.transpose(2, 0, 1), strict=True):
        fraction = (values > cfg["closure_gate_db"]).all(axis=1).mean()
        print(split, phone, "closure low band shift dB", np.round(np.quantile(values, [.1, .5, .9]), 3),
              "distinct bases", fraction)


def fit(config, cache):
    _, train, _, records = collect(config, cache / "train", "train")
    # Each direction reads only its donor place and uses a fixed unit step.
    delta = (train[..., 1::2, :, :] - train[..., ::2, :, :]).mean(axis=(0, 1))
    if not np.array_equal(delta[:, VIEWS.index("matched_vowel")], np.zeros((2, 13))):
        raise ValueError("Pretreatment negative control differs")
    save_json(cache / "frozen.json", dict(config_sha256=config_digest(config),
                                         train_manifest_sha256=sha256(cache / "train/waveforms.json"),
                                         train_wavs=len(records), donor_labels=[list(x[:2]) for x in PLACES],
                                         views=VIEWS, shift=delta.tolist()))


def ratio_gain(before, after):
    return 1 - after.mean()/before.mean() if before.mean() else None


def score_direction(vectors, shifts, donor, target, name, indices, view_name, i, coefficients=None):
    if coefficients is None:
        coefficients = slice(0, None) if view_name == "main_c0" else slice(1, None)
    pair = vectors[..., 2*target:2*target+2, i, coefficients]
    truth = pair[..., 1, :] - pair[..., 0, :]
    delta = shifts[donor, i, coefficients]
    loss_before = (truth**2).mean(axis=-1).mean(axis=-1)
    loss_after = ((truth-delta)**2).mean(axis=-1).mean(axis=-1)
    loss_reverse = ((truth+delta)**2).mean(axis=-1).mean(axis=-1)
    if loss_before.mean():
        base = loss_before[indices].mean(axis=1)
        residual = loss_after[indices].mean(axis=1)
        gains = 1 - residual/base
        lo, hi = np.quantile(gains, [.025, .975]).tolist()
    else:
        lo, hi = None, None
    target_mean = truth.mean(axis=(0, 1))
    norm_product = np.linalg.norm(delta)*np.linalg.norm(target_mean)
    target_noise_mse = float(((pair[:, 0, 1, :] - pair[:, 1, 1, :])**2).mean())
    result = dict(direction=name, view=view_name, n=len(truth), identity_mse=float(loss_before.mean()),
                  transfer_mse=float(loss_after.mean()), reverse_sign_mse=float(loss_reverse.mean()),
                  target_noise_mse=target_noise_mse,
                  gain=ratio_gain(loss_before, loss_after), gain_lower_95=lo, gain_upper_95=hi,
                  improved_bases=int(np.sum(loss_after < loss_before)),
                  cosine_of_mean_shifts=float(delta @ target_mean / norm_product) if norm_product else None,
                  donor_shift_norm=float(np.linalg.norm(delta)), target_shift_norm=float(np.linalg.norm(target_mean)))
    pairs = [dict(direction=name, view=view_name, basis=basis, identity_mse=float(before), transfer_mse=float(after),
                  reverse_sign_mse=float(reverse))
             for basis, (before, after, reverse) in enumerate(zip(loss_before, loss_after, loss_reverse, strict=True))]
    weight_rows = [dict(direction=name, view=view_name, coefficient=coefficient,
                        donor_shift=float(d), test_target_shift=float(t))
                   for coefficient, d, t in zip(np.arange(vectors.shape[-1])[coefficients], delta, target_mean, strict=True)]
    return result, pairs, weight_rows


def identities(records):
    noise = {row["noise_seed"] for row in records}
    conditions = {(row["f0_hz"], row["pressure_dpa"], row["closure_samples"]) for row in records}
    return noise, conditions


def evaluate(config, cache, run):
    cfg, vectors, acoustic, test_records = collect(config, cache / "test", "test")
    frozen_path = cache / "frozen.json"
    frozen = json.loads(frozen_path.read_bytes())
    train_manifest_path = cache / "train/waveforms.json"
    if frozen["config_sha256"] != config_digest(config) or frozen["train_manifest_sha256"] != sha256(train_manifest_path):
        raise ValueError("The protocol or training records changed after freeze")
    train_records = json.loads(train_manifest_path.read_bytes())["records"]
    if any(a & b for a, b in zip(identities(train_records), identities(test_records), strict=True)):
        raise ValueError("Training and test share a noise seed or complete source condition")
    indices = np.random.default_rng(cfg["bootstrap"]["seed"]).integers(len(vectors), size=(cfg["bootstrap"]["draws"], len(vectors)))
    shifts = np.asarray(frozen["shift"])
    if tuple(frozen["views"]) != VIEWS or shifts.shape != (2, len(VIEWS), 13):
        raise ValueError("Invalid frozen MFCC coefficient ordering or dimensions")
    results, pairs, weights = [], [], []
    for donor, target, name in ((0, 1, "t_to_d_on_p_to_b"), (1, 0, "p_to_b_on_t_to_d"),
                                (0, 0, "t_to_d_on_t_to_d"), (1, 1, "p_to_b_on_p_to_b")):
        for i, view in enumerate(VIEWS):
            row, details, contributions = score_direction(vectors, shifts, donor, target, name, indices, view, i)
            results.append(row)
            pairs.extend(details)
            weights.extend(contributions)
    gate, acoustics = [], []
    for i, (voiceless, voiced, place) in enumerate(PLACES):
        before, after = acoustic[..., 2*i, 0], acoustic[..., 2*i+1, 0]
        per_before, per_after = acoustic[..., 2*i, 1], acoustic[..., 2*i+1, 1]
        effect = after - before
        good = (effect > cfg["closure_gate_db"]).all(axis=1)
        gate.append(dict(place=place, passing_bases=int(good.sum()), n=len(good),
                         threshold_db=cfg["closure_gate_db"], p50_db=float(np.median(effect)),
                         periodicity_before_p50=float(np.median(per_before)), periodicity_after_p50=float(np.median(per_after)),
                         qualified=bool(good.mean() >= cfg["closure_gate_fraction"])))
        for basis, replica in np.ndindex(effect.shape):
            acoustics.append(dict(place=place, basis=basis, replica=replica, voiceless=voiceless,
                                  voiced=voiced, voiceless_db=float(before[basis, replica]),
                                  voiced_db=float(after[basis, replica]), difference_db=float(effect[basis, replica]),
                                  voiceless_periodicity=float(per_before[basis, replica]),
                                  voiced_periodicity=float(per_after[basis, replica])))
    write_table(run / "tables/transfer.csv", results)
    write_table(run / "tables/per_basis.csv", pairs)
    write_table(run / "tables/coefficient_shifts.csv", weights)
    write_table(run / "tables/closure_acoustics.csv", acoustics)
    save_json(run / "results/summary.json", dict(closed_split=len(vectors), gates=gate, primary=results[0],
                                                 reverse=results[len(VIEWS)], frozen_sha256=sha256(frozen_path)))
    plot(run, results, weights)
    print(json.dumps(dict(gates=gate, primary=results[0], reverse=results[len(VIEWS)]), indent=2))


def plot(run, results, weights):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    fig, (ax, coefficients) = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    order = ["main", "main_c0", "closure", "release", "after_release"]
    names = ["Все (C1–C12)", "Все (C0–C12)", "Смычка", "Раскрытие", "После раскрытия"]
    for direction, offset, label in (("t_to_d_on_p_to_b", -.12, "t→d на p→b"),
                                      ("p_to_b_on_t_to_d", .12, "p→b на t→d")):
        stats = {r["view"]: r for r in results if r["direction"] == direction}
        value, lo, hi = (np.array([stats[key][name] for key in order])*100
                         for name in ("gain", "gain_lower_95", "gain_upper_95"))
        ax.errorbar(value, np.arange(len(order))+offset, xerr=np.maximum(0, [value-lo, hi-value]),
                    fmt="o", capsize=3, label=label)
    ax.axvline(0, color="0.4", linewidth=.8)
    ax.set(yticks=np.arange(len(order)), yticklabels=names, xlabel="Снижение MSE к исходному вектору, %")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    view = [row for row in weights if row["direction"] == "t_to_d_on_p_to_b" and row["view"] == "main"]
    for field, label in (("donor_shift", "t→d, обучение"), ("test_target_shift", "p→b, тест")):
        coefficients.plot([row["coefficient"] for row in view], [row[field] for row in view], "o-", label=label)
    coefficients.axhline(0, color="0.4", linewidth=.8)
    coefficients.set(xlabel="Коэффициент MFCC", ylabel="Средний сдвиг", xticks=range(1, 13))
    coefficients.legend(fontsize=8)
    folder = run / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(folder / f"jd2_mfcc_voicing.{ext}")
    plt.close(fig)


def record(config, cache, run, commit):
    cfg = json.loads(config.read_bytes())
    vtl = verify_vtl(cfg)
    inputs = [config.resolve(), ROOT / cfg["tract_recipes"], vtl / "JD2.speaker", vtl / "VocalTractLabApi.dll",
              *(cache / split / "waveforms.json" for split in ("train", "test")), cache / "frozen.json"]
    save_json(run / "manifest.json", dict(
        schema_version=1, run_id=run.name, kind="contrast_transfer", status="completed", created_utc=utc_now(),
        code=dict(repository="https://github.com/Cogniscy/AWM_test", commit=commit, dirty=False, source_files={}),
        environment=environment(), data=[dict(id=p.resolve().relative_to(ROOT).as_posix(), sha256=sha256(p)) for p in inputs],
        models=[dict(name="VocalTractLab 2.4 / JD2", revision="Geometric glottis 2025",
                     weights_sha256=cfg["speaker_sha256"])],
        randomness=dict(seeds=[cfg["splits"][key][1] for key in ("development", "train", "test")]+[cfg["bootstrap"]["seed"]],
                        note="Each synthetic basis has two matched noise realizations. Bootstrap resamples test bases."),
        commands=["commands.ps1 -Phase train", "commands.ps1 -Phase test", f"commands.ps1 -Phase record -Commit {commit}"],
        artifacts=artifact_inventory(run), reproducibility=dict(level="completed_stage_with_sources_and_exact_commands",
            limitations=["one synthetic speaker and one vowel context", "two consonant places and one glottal contrast"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, choices=("synth", "audit", "fit", "evaluate", "record"))
    cli.add_argument("--config", type=Path, default=ROOT / "configs/jd2_mfcc_voicing_v1.json")
    cli.add_argument("--cache", type=Path, default=ROOT / "local-data/jd2-mfcc-voicing")
    cli.add_argument("--split", choices=("development", "train", "test"))
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--commit")
    args = cli.parse_args()
    if args.phase in ("synth", "audit") and args.split is None:
        cli.error("--split is required")
    if args.phase in ("evaluate", "record") and args.run is None:
        cli.error("--run is required")
    if args.phase == "synth":
        synthesize(args.config, args.split, args.cache / args.split, args.workers)
    elif args.phase == "audit":
        audit(args.config, args.cache / args.split, args.split)
    elif args.phase == "fit":
        fit(args.config, args.cache)
    elif args.phase == "evaluate":
        evaluate(args.config, args.cache, args.run)
    elif args.commit is not None and len(args.commit) == 40:
        record(args.config, args.cache, args.run, args.commit)
    else:
        cli.error("--record requires the full --commit")
