"""Prepare and acoustically qualify a blinded, local Russian vowel listening pilot."""

import csv
import hashlib
import json
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

from audit_h4_corpus_formants import frequencies
from phoneme_embeddings.audio import read_wav
from research_common import save_json, sha256
from score_h4_hubert_routes import read_json, write_rows

PROTOCOL = Path("configs/h4_vowel_identification_pilot_v1.json")
ACOUSTIC = Path("configs/h4_f2_corpus_audit.json")
AUDIT = Path("local-data/h4-corpres-formants")
RUN = Path("experiments/runs/2026-11-29_h4-vowel-identification-pilot")
LISTEN = Path("local-data/h4-vowel-identification-pilot")
TEMPLATE = Path("scripts/h4_identification_pilot.html")


def acoustic(values, fs, center, ceiling):
    sound = parselmouth.Sound(values, sampling_frequency=fs)
    times = center + np.array([-.005, 0., .005])
    first, second = [sound.to_formant_burg(time_step=.005, max_number_of_formants=5,
                                         maximum_formant=limit, window_length=.025)
                     for limit in (ceiling, ceiling+250)]
    pitch = sound.to_pitch_ac(time_step=.005,pitch_floor=70,pitch_ceiling=500)
    values = pitch.selected_array["frequency"]
    selected = values[(abs(pitch.xs()-center) <= .0125) & (values > 0)]
    if not len(selected):
        raise ValueError("unvoiced midpoint")
    band = np.array([first.get_bandwidth_at_time(i, center) for i in (1,2)])
    f = np.stack([frequencies(item,times) for item in (first,second)])
    if not np.isfinite(f).all() or not np.isfinite(band).all() or min(f[:,1]-f[:,0]) < 150:
        raise ValueError("unstable formant estimates")
    return f, float(np.median(selected)), np.clip(band, 50, 260)


def pitched(raw, fs, envelope, semitones):
    sound = parselmouth.Sound(raw, sampling_frequency=fs)
    output = call(sound, "Change speaker", 70., 500., 1., 2**(semitones/12), 1., 1.).values[0]
    if abs(len(raw)-len(output)) > 2:
        raise ValueError("pitch resynthesis changed duration")
    output = np.pad(output,(0,max(0,len(raw)-len(output))))[:len(raw)]
    return raw + envelope*(output-raw)


def resonator_edit(source, fs, base, width, delta, envelope):
    size = 1 << int(np.ceil(np.log2(2*len(source))))
    z = np.exp(-2j*np.pi*np.arange(size//2+1)/size)
    filter_ = np.ones(len(z),dtype=np.complex128)
    for f,b,d in zip(base,width,delta,strict=True):
        radius = np.exp(-np.pi*b/fs)
        original = 1 - 2*radius*np.cos(2*np.pi*f/fs)*z + (radius*z)**2
        shifted = 1 - 2*radius*np.cos(2*np.pi*(f+d)/fs)*z + (radius*z)**2
        filter_ *= original/shifted
    edited = np.fft.irfft(np.fft.rfft(source,n=size)*filter_,n=size)[:len(source)]
    return source + envelope*(edited-source)


def calibrate(source, fs, center, ceiling, envelope, reference, desired, pitch_desired, cfg):
    base, _, bw = acoustic(source,fs,center,ceiling)
    target = reference[0]+desired
    shift = target[0]-base[0]
    best = None
    for _ in range(5):
        edit = resonator_edit(source,fs,base[0],bw,shift,envelope)
        output = acoustic(edit,fs,center,ceiling)
        error = output[0]-reference[0]-desired
        pitch_delta = 12*np.log2(output[1]/reference[1])
        residual = max(abs(error).max()/cfg["formant_tolerance_hz"],
                       abs(pitch_delta-pitch_desired)/cfg["pitch_tolerance_st"])
        if best is None or residual < best[0]:
            best = (residual,edit,error+desired,pitch_delta)
        if residual <= 1:
            return best
        step = []
        for bump in np.eye(2)*12:
            f,_,_ = acoustic(resonator_edit(source,fs,base[0],bw,shift+bump,envelope),fs,center,ceiling)
            step.append(((f-output[0])/12).reshape(-1))
        jac = np.asarray(step).T
        change = np.linalg.lstsq(np.vstack([jac, .10*np.eye(2)]), np.r_[-error.flatten(),0,0],rcond=None)[0]
        shift = np.clip(shift+np.clip(change,-55,55),-130,130)
    return best


def variants(row, source, cfg, ceiling):
    fs = source.sample_rate
    radius = round(fs*cfg["clip_ms"]/2000)
    midpoint = round(float(row["midpoint_s"])*fs)
    if midpoint < radius or midpoint+radius > len(source.samples):
        raise ValueError("context bounds")
    raw = source.samples[midpoint-radius:midpoint+radius,0].astype(float)
    center = radius/fs
    t = abs(np.arange(len(raw))/fs-center)
    half = min(.090,float(row["duration_s"])*.45)
    skirt = np.clip((half-t)/.025,0,1)
    envelope = .5-.5*np.cos(np.pi*skirt)
    sham = pitched(raw, fs, envelope, 0)
    reference = acoustic(sham,fs,center,ceiling)
    observed = acoustic(raw,fs,center,ceiling)
    conditions = {}
    raw_pitch = 12*np.log2(observed[1]/reference[1])
    raw_formant = observed[0]-reference[0]
    if max(abs(raw_formant).max()/cfg["formant_tolerance_hz"], abs(raw_pitch)/cfg["pitch_tolerance_st"]) > 1:
        raise ValueError("sham acoustic drift")
    conditions.update(raw=(raw,raw_formant,raw_pitch),sham=(sham,np.zeros((2,2)),0.))
    prepared = {0:sham}
    for key, f1, f2, pitch in cfg["conditions"][2:]:
        if pitch not in prepared:
            prepared[pitch] = pitched(raw,fs,envelope,pitch)
        fit = calibrate(prepared[pitch],fs,center,ceiling,envelope,reference,np.array([f1,f2]),pitch,cfg)
        residual, x, formants, delta = fit
        if residual > 1:
            raise ValueError("acoustic tolerance: "+key)
        x *= np.sqrt(np.mean(sham**2)/np.mean(x**2))
        conditions[key] = x, formants, delta
    scale = min(.9/max(np.max(abs(x)) for x,*_ in conditions.values()),
                .055/np.sqrt(np.mean(sham**2)))
    digital = {name:np.rint(scale*x*32767).astype("<i2") for name,(x,_,_) in conditions.items()}
    ref_f, ref_pitch, _ = acoustic(digital["sham"].astype(float)/32767,fs,center,ceiling)
    qualified = {}
    for key,f1,f2,pitch in cfg["conditions"]:
        f, f0, _ = acoustic(digital[key].astype(float)/32767,fs,center,ceiling)
        shift, st = f-ref_f, 12*np.log2(f0/ref_pitch)
        if (abs(shift-np.array([f1,f2])).max()>cfg["formant_tolerance_hz"]
                or abs(st-pitch)>cfg["pitch_tolerance_st"]):
            raise ValueError("PCM acoustic tolerance: "+key)
        qualified[key] = digital[key], shift, st
    return fs, qualified


def packet():
    cfg = read_json(PROTOCOL)
    source_cfg = read_json(ACOUSTIC)
    files = {r["stem"]:r for r in read_json(AUDIT/"inputs.json")["files"]}
    groups = defaultdict(list)
    with (AUDIT/"measurements.csv").open(encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["speaker"] in cfg["speakers"] and row["label"] in cfg["labels"] and row["f1_alt"]
                    and float(row["duration_s"])*1000 >= cfg["min_vowel_ms"] and row["left"] and row["right"]):
                error = sum(abs(float(row[k])-float(row[k+"_alt"])) for k in ("f1","f2"))
                groups[row["speaker"],row["label"]].append((error,row))
    selected, stimuli, rejects, attempts = [], [], defaultdict(int), []
    (LISTEN/"audio").mkdir(parents=True,exist_ok=True)
    root = Path(source_cfg["audio_root"])
    used = set()
    for speaker in cfg["speakers"]:
        for label in cfg["labels"]:
            pool = sorted(groups[speaker,label],key=lambda rr:(rr[0],rr[1]["stem"],int(rr[1]["index"])))
            candidates = 0
            for disagreement,row in pool:
                stem = row["stem"]
                if stem in used:
                    continue
                if candidates>=cfg["max_candidates_per_speaker_vowel"]:
                    break
                candidates += 1
                wav = (root/stem).with_suffix(".wav")
                digest = sha256(wav)
                if digest != files[stem]["wav_sha256"]:
                    raise ValueError(f"Source waveform changed: {stem}")
                try:
                    sr, signals = variants(row,read_wav(wav),cfg,source_cfg["speakers"][speaker])
                except (ValueError, parselmouth.PraatError) as ex:
                    key = str(ex).splitlines()[0]
                    rejects[speaker,label,key] += 1
                    continue
                base = f"b{len(selected)+1:03d}"
                used.add(stem)
                selected.append(dict(base=base,**row, wav_sha256=digest,ceiling_disagreement=disagreement))
                for index,(name,f1,f2,pitch) in enumerate(cfg["conditions"]):
                    samples, actual, st = signals[name]
                    digest_id = hashlib.sha256(f'{cfg["seed"]}/{base}/{name}'.encode()).hexdigest()[:12]
                    target = LISTEN/"audio"/f"{digest_id}.wav"
                    with wave.open(str(target),"wb") as out:
                        out.setparams((1,2,sr,0,"NONE","not compressed"))
                        out.writeframes(samples.tobytes())
                    stimuli.append(dict(base=base,stimulus=digest_id,condition=name,slot=index,speaker=speaker,
                                        label=label,f1_requested=f1,f2_requested=f2,pitch_requested=pitch,
                                        f1_measured=float(actual[0,0]),f2_measured=float(actual[0,1]),
                                        f1_alt=float(actual[1,0]),f2_alt=float(actual[1,1]),
                                        pitch_measured=float(st),wav_sha256=sha256(target)))
                if sum(s["speaker"]==speaker and s["label"]==label for s in selected)>=cfg["bases_per_speaker_vowel"]:
                    break
            accepted = sum(s["speaker"]==speaker and s["label"]==label for s in selected)
            attempts.append(dict(speaker=speaker,label=label,candidates=candidates,accepted=accepted))
            print(f"{speaker} {label}: {accepted} / {candidates} bases",flush=True)
    write_rows(RUN/"tables/coverage.csv",attempts)
    if rejects:
        write_rows(RUN/"tables/rejections.csv",[dict(speaker=s,label=l,reason=e,n=n) for (s,l,e),n in sorted(rejects.items())])
    if not stimuli:
        raise ValueError("No common acoustically qualified stimuli; see the coverage and rejection tables")
    write_rows(RUN/"tables/source_bases.csv",selected)
    write_rows(RUN/"tables/acoustic_qa.csv",stimuli)
    n_cond = len(cfg["conditions"])
    rng = np.random.default_rng(cfg["seed"])
    lists = []
    by_base = np.asarray([r["stimulus"] for r in stimuli]).reshape(len(selected),n_cond)
    for shift in range(n_cond):
        pos = (np.arange(len(selected))+shift)%n_cond
        lists.append(rng.permutation(by_base[np.arange(len(selected)),pos]).tolist())
    save_json(RUN/"results/trial_lists.json",lists)
    html = TEMPLATE.read_text(encoding="utf-8").replace("@@BLOCKS@@",json.dumps(lists))
    (LISTEN/"index.html").write_text(html,encoding="utf-8")
    save_json(RUN/"results/summary.json",dict(bases=len(selected),waveforms=len(stimuli),blocks=n_cond,
              trials_per_block=len(selected),participant_responses=0,seed=cfg["seed"],
              package_sha256=sha256(LISTEN/"index.html"), protocol_sha256=sha256(PROTOCOL)))


if __name__ == "__main__":
    packet()
