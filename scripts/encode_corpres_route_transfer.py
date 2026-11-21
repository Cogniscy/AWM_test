"""Sample aligned B1 tokens and extract the matched 140-ms CORPRES panel."""

import argparse
import csv
import heapq
from collections import Counter, defaultdict
from pathlib import Path
import wave

import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.functional import resample

from encode_h4_contentvec_routes import CUDAFrames
from encode_h4_hubert_routes import normalized, wave_data
from encode_h4_wavjepa_routes import WavJEPA
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.audited_b1 import read_b1
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
from research_common import environment, save_json, sha256
from score_h4_hubert_routes import read_json, write_rows


REPRESENTATIONS = ("hubert", "contentvec-l0", "contentvec-l12", "wavjepa")
MODEL_CONFIGS = {name: Path(f"configs/h4_{name}_routes_v1.json") for name in ("hubert", "contentvec", "wavjepa")}
FOLDS = ("train", "validation", "test")


def select_tokens(cfg):
    inventory = Path(cfg["inventory"])
    corpus = Path(cfg["corpus"])
    with inventory.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if not r["structural_exclusion"]
                and r["speaker_split"] == r["family_split"] and r["speaker_split"] in FOLDS]
    for key in ("speaker", "family"):
        groups = [{r[key] for r in rows if r["speaker_split"] == fold} for fold in FOLDS]
        if sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError(f"Split overlap for {key}")
    rng = np.random.default_rng(cfg["seed"])
    labels = set(read_json(Path(cfg["graph"]))["labels"])
    ranked, candidates = defaultdict(list), Counter()
    for n, row in enumerate(rows):
        stem = corpus / "audio" / row["stem"]
        with wave.open(str(stem) + ".wav", "rb") as source:
            channels, width, rate, count, *_ = source.getparams()
        segments = read_b1(Path(str(stem) + ".seg_B1"), rate, width, channels, count)
        fold, speaker = row["speaker_split"], row["speaker"]
        limit = cfg["tokens_per_speaker_label"][fold]
        length = round(cfg["window_s"] * rate)
        for segment in segments:
            a, b = segment["start_sample"], segment["end_sample"]
            label = segment["label"]
            start = (a + b + 1) // 2 - length // 2
            if (label not in labels or (b-a)/rate < cfg["minimum_phone_s"]
                    or start < 0 or start + length > count):
                continue
            key = (fold, speaker, label)
            candidates[key] += 1
            entry = (float(rng.random()), n, segment["id"], start, length, (b-a)/rate)
            bucket = ranked[key]
            if len(bucket) < limit:
                heapq.heappush(bucket, entry)
            else:
                heapq.heappushpop(bucket, entry)
        if n and n % 4000 == 0:
            print("B1 utterances scanned", n, "/", len(rows), flush=True)
    tokens, coverage = [], []
    for (fold, speaker, label), bucket in sorted(ranked.items()):
        for _, n, segment, start, length, duration in bucket:
            row = rows[n]
            tokens.append(dict(fold=fold, speaker=speaker, label=label, family=row["family"],
                               stem=row["stem"], segment=segment, start=start, samples=length, phone_s=duration))
        coverage.append(dict(fold=fold, speaker=speaker, label=label, candidates=candidates[fold, speaker, label],
                             selected=len(bucket)))
    tokens.sort(key=lambda r: (r["stem"], r["segment"]))
    return tokens, coverage


def make_panel(cfg, cache, run, protocol):
    marker = cache / "panel.json"
    if marker.exists():
        record = read_json(marker)
        if record["config_sha256"] != sha256(protocol):
            raise ValueError("Cached panel uses a different protocol")
        for key in ("tokens", "waveforms", "sources"):
            item = cache / record[key]["file"]
            if sha256(item) != record[key]["sha256"]:
                raise ValueError(f"Cached panel file changed: {item}")
        return
    cache.mkdir(parents=True, exist_ok=True)
    tokens, coverage = select_tokens(cfg)
    indices = defaultdict(list)
    for i, row in enumerate(tokens):
        indices[row["stem"]].append(i)
    length = round(cfg["window_s"] * 16000)
    bank = np.empty((len(tokens), length), dtype=np.float32)
    by_rate, used = defaultdict(list), []

    def flush(rate):
        ids, audio = zip(*by_rate[rate], strict=True)
        shaped = resample(torch.from_numpy(np.stack(audio)), rate, 16000).numpy()
        if shaped.shape[1] not in (length, length + 1):
            raise ValueError("Unexpected resampled window length")
        bank[list(ids)] = shaped[:, :length]
        by_rate[rate].clear()

    for stem, selected in indices.items():
        path = Path(cfg["corpus"]) / "audio" / (stem + ".wav")
        audio = read_wav(path)
        used.append(dict(stem=stem, wav_sha256=sha256(path), b1_sha256=sha256(path.with_suffix(".seg_B1"))))
        for i in selected:
            row = tokens[i]
            cut = audio.samples[row["start"]:row["start"]+row["samples"], 0]
            if len(cut) != row["samples"]:
                raise ValueError(f"Truncated corpus window: {path}")
            by_rate[audio.sample_rate].append((i, cut))
        if len(by_rate[audio.sample_rate]) >= 128:
            flush(audio.sample_rate)
    for rate, items in by_rate.items():
        if items:
            flush(rate)
    if not np.isfinite(bank).all():
        raise ValueError("Invalid corpus waveform")
    with (cache / "waveforms.npy").open("wb") as stream:
        np.save(stream, bank, allow_pickle=False)
    save_json(cache / "tokens.json", tokens)
    save_json(cache / "sources.json", used)
    write_rows(run / "tables/coverage.csv", coverage)
    summaries = {}
    for fold in FOLDS:
        subset = [r for r in tokens if r["fold"] == fold]
        fraction = np.minimum(1., np.array([r["phone_s"] for r in subset])/cfg["window_s"])
        summaries[fold] = dict(tokens=len(subset), speakers=sorted({r["speaker"] for r in subset}),
                               labels=len({r["label"] for r in subset}), utterances=len({r["stem"] for r in subset}),
                               phone_fraction_p10_p50_p90=np.quantile(fraction, [.1, .5, .9]).tolist(),
                               fully_inside_phone=int((fraction == 1.).sum()))
    record = dict(config_sha256=sha256(protocol), folds=summaries,
                  inventory_sha256=sha256(Path(cfg["inventory"])), device=torch.cuda.get_device_name(),
                  environment=environment())
    for key, name in (("tokens", "tokens.json"), ("waveforms", "waveforms.npy"), ("sources", "sources.json")):
        record[key] = dict(file=name, sha256=sha256(cache / name))
    save_json(run / "panel.json", record)
    save_json(marker, record)
    print("CORPRES panel", summaries, flush=True)


def wavjepa_frames(net, signal):
    samples = signal.shape[-1]
    padded = F.pad(signal[:, None], (0, net.model.target_length-samples))
    first, *remaining = net.extract.cnn.children()
    first_conv = first[0]
    valid_first = (samples-first_conv.kernel_size[0]) // first_conv.stride[0] + 1
    # Only the first frontend block computes statistics over the padded time axis.
    features = first(net.normalize(padded))[:, :, :valid_first].contiguous()
    for block in remaining:
        features = block(features)
    count = net.valid_frames(samples)
    if features.shape[-1] != count:
        raise ValueError("Optimized WavJEPA convolution changed the supported frame grid")
    local = net.model.feature_norms(features.transpose(1,2))
    if net.model.post_extraction_mapper is not None:
        local = net.model.post_extraction_mapper(local)
    return net.encoder((local+net.positions[:, :count]).contiguous())


def jd2_parity(infer, names):
    paths = {
        "hubert": "h4-hubert-routes",
        "contentvec-l0": "h4-contentvec-routes-cuda/l0",
        "contentvec-l12": "h4-contentvec-routes-cuda/l12",
        "wavjepa": "h4-wavjepa-routes/l12",
    }
    directory = Path("local-data/h4-hubert-routes/train")
    cfg = read_json(MODEL_CONFIGS["hubert"])
    seen, windows, indices = set(), [], []
    for i, row in enumerate(read_json(directory/"states.json")):
        if row["family"] not in seen:
            rate, _, crop, _, _ = wave_data(directory,row,cfg,{})
            windows.append(crop)
            indices.append(i)
            seen.add(row["family"])
    source = resample(torch.as_tensor(np.concatenate(windows)),rate,16000).cuda()
    errors = {}
    for tag, frames in zip(names,infer(source),strict=True):
        with np.load(Path("local-data")/paths[tag]/"train/vectors.npz") as archive:
            expected = archive["z"][indices,0].reshape(-1,frames.shape[-1])
        observed = normalized(frames.mean(1))
        errors[tag] = float(np.linalg.norm(observed-expected,axis=1).max())
        if errors[tag] > .01:
            raise ValueError(f"CORPRES encoder disagrees with frozen JD2 vectors: {errors}")
    return errors


@torch.inference_mode()
def extract(name, cfg, cache, run):
    config = read_json(MODEL_CONFIGS[name])
    bank = np.load(cache / "waveforms.npy", mmap_mode="r")
    marker = cache / f"{name}-encoding.json"
    if marker.exists():
        record = read_json(marker)
        if record["waveforms_sha256"] != sha256(cache / "waveforms.npy"):
            raise ValueError("Embeddings use a different waveform panel")
        for representation, digest in record["vectors"].items():
            if sha256(cache / f"{representation}.npy") != digest:
                raise ValueError(f"Corrupted embedding cache: {representation}")
        return
    if name == "hubert":
        checkpoint = Path(config["encoder"])
        if sha256(checkpoint) != config["encoder_sha256"]:
            raise ValueError("Unexpected HuBERT-Soft checkpoint")
        net = HubertSoftEncoder(checkpoint, "cuda").model.eval()
        outputs, digest = ("hubert",), config["encoder_sha256"]
        def infer(signal):
            return (net.units(signal[:, None]),)
    elif name == "contentvec":
        net = CUDAFrames(cache/"contentvec-export", config["checkpoint_sha256"])
        outputs, digest = ("contentvec-l0", "contentvec-l12"), config["checkpoint_sha256"]
        infer = net
    else:
        net = WavJEPA(config)
        outputs, digest = ("wavjepa",), config["checkpoint_sha256"]
        probe = torch.as_tensor(bank[:2].copy(),device="cuda")
        torch.testing.assert_close(wavjepa_frames(net,probe),net.frames(probe,verify=True),atol=1e-4,rtol=1e-4)
        def infer(signal):
            return (wavjepa_frames(net,signal),)
    benchmark = jd2_parity(infer,outputs)
    blocks = defaultdict(list)
    for start in range(0, len(bank), cfg["extraction_batch"]):
        signal = torch.from_numpy(bank[start:start+cfg["extraction_batch"]].copy()).cuda()
        frames = infer(signal)
        for tag, frame in zip(outputs, frames, strict=True):
            blocks[tag].append(normalized(frame.mean(1)))
        if start % (cfg["extraction_batch"]*50) == 0:
            print(name, start, "/", len(bank), flush=True)
    vectors = {}
    for name_out in outputs:
        matrix = np.concatenate(blocks[name_out])
        if len(matrix) != len(bank) or not np.isfinite(matrix).all() or not np.allclose(
                np.linalg.norm(matrix, axis=1), 1., atol=1e-5, rtol=0):
            raise ValueError(f"Invalid features from {name_out}")
        target = cache / f"{name_out}.npy"
        np.save(target, matrix, allow_pickle=False)
        vectors[name_out] = sha256(target)
    record = dict(model=name, checkpoint_sha256=digest, config_sha256=sha256(MODEL_CONFIGS[name]),
                  waveforms_sha256=sha256(cache / "waveforms.npy"), vectors=vectors,
                  jd2_crop_max_l2=benchmark, cudnn_enabled=torch.backends.cudnn.enabled, environment=environment())
    if name == "contentvec":
        record["export_manifest_sha256"] = sha256(cache/"contentvec-export/export.json")
        record["cuda_export_parity"] = net.parity
    save_json(run / f"{name}-encoding.json", record)
    save_json(marker, record)
    print(name, len(bank), "tokens embedded", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/corpres_route_transfer_v1.json"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    config = read_json(args.config)
    make_panel(config, args.cache, args.run, args.config)
    for model in MODEL_CONFIGS:
        extract(model, config, args.cache, args.run)
        torch.cuda.empty_cache()
