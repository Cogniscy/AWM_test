"""Archive the measured signals, qualification and HuBERT results of the alternate-synthesis pilot."""

import argparse
import csv
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import parselmouth

from research_common import ROOT, artifact_inventory, environment, save_json, sha256, utc_now
from score_h4_hubert_routes import l2, observe, open_split, train_dataset, true_intermediate, write_rows
from synthesize_h4_praat_routes import ROUTES, acoustic_readings, summarize

LOCAL = ROOT / "local-data"
EXTERNAL = ROOT / "local-models/alternate-articulation"
PRAAT = ROOT / "configs/h4_praat_routes_v1.json"
JASS = ROOT / "configs/h4_artisynth_routes_v1.json"


def qualified_acoustics(path):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        groups.setdefault(row["basis"], []).append(row["qualified"] == "True")
    return groups, dict(repeats_pass=sum(sum(v) for v in groups.values()), repeats=len(rows),
                        bases_pass=sum(all(v) for v in groups.values()), bases=len(groups))


def probes(run, cfg):
    tada = LOCAL / "h4-tada-routes-v1"
    raw_tada = {r: np.loadtxt(tada / r / f"{r}_signal.csv") for r in ROUTES}
    gain = 16000 / max(float(np.max(np.abs(v))) for v in raw_tada.values())
    for route, signal in raw_tada.items():
        pcm = np.rint(signal * gain).astype("<i2")
        with wave.open(str(tada / route / f"{route}.wav"), "wb") as writer:
            writer.setparams((1, 2, 10000, 0, "NONE", None))
            writer.writeframes(pcm.tobytes())

    summary, endpoint_rows = {}, []
    for name, folder in (("CASY", tada), ("JASS Webster", LOCAL / "h4-artisynth-routes/webster"),
                         ("JASS Kelly–Lochbaum", LOCAL / "h4-artisynth-routes/kelly")):
        records = []
        for route in ROUTES:
            wav = (folder / route if name == "CASY" else folder) / f"{route}.wav"
            with wave.open(str(wav), "rb") as stream:
                samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
                rate = stream.getframerate()
            acoustics = acoustic_readings(samples, cfg | {"sample_rate": rate})
            for stage, measurement in enumerate(acoustics):
                center = cfg["centers_s"][stage]
                crop = samples[round((center-.04)*rate):round((center+.04)*rate)].astype(float) / 32768
                endpoint_rows.append(dict(engine=name, route=route, stage=stage, time_s=center,
                                          **measurement, rms=float(np.sqrt(np.mean(crop**2)))))
            records.append(dict(basis=name, noise=0, route=route, acoustic=acoustics, tract=[None]))
        summary[name] = summarize(records, cfg["screen"])[0]

    metrics_dir = run / "tables"
    write_rows(metrics_dir / "probe_windows.csv", endpoint_rows)
    write_rows(metrics_dir / "probe_endpoints.csv", list(summary.values()))
    examples = []
    for name in ("tick", "kick"):
        wav = EXTERNAL / f"tube-a-{name}.wav"
        sound = parselmouth.Sound(str(wav))
        examples.append(dict(name=f"a {name}", sample_rate=int(sound.sampling_frequency),
                             samples=sound.n_samples, duration_s=sound.duration, sha256=sha256(wav)))
    write_rows(metrics_dir / "tubetalker_demo_files.csv", examples)
    return summary, endpoint_rows


def plot(rows, run):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.1), constrained_layout=True, sharey=True)
    for ax, engine in zip(axes, ("CASY", "JASS Kelly–Lochbaum"), strict=True):
        for route, label, color in (("AB", "Губы → язык", "#056d76"), ("BA", "Язык → губы", "#a23e32")):
            items = [item for item in rows if item["engine"] == engine and item["route"] == route]
            ax.plot([r["stage"] for r in items], [r["f2"] for r in items], "o-", label=label, color=color)
        for route, mark, label in (("AH", "s", "Только губы"), ("BH", "^", "Только язык"), ("HH", "D", "Удержание")):
            target = next(item for item in rows if item["engine"] == engine and item["route"] == route and item["stage"] == 2)
            ax.scatter(2.08, target["f2"], marker=mark, facecolors="none", edgecolors="#404040", label=label)
        ax.set(title=engine, xticks=[0, 1, 2], xticklabels=["Исходное", "Шаг 1", "Конец"])
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("F2, Гц")
    axes[1].legend(loc="upper center", fontsize=7)
    folder = run / "figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("svg", "pdf"):
        fig.savefig(folder / f"alternate_route_f2.{suffix}")
    plt.close(fig)


def jass_diagnostics(run, jass):
    cache = LOCAL / "h4-artisynth-panel"
    held = open_split(JASS, cache / "test")
    panel = held["iu"]
    frozen = json.loads((jass / "results/frozen.json").read_bytes())
    tau = next(item["tau"] for item in frozen["calibration"] if item["mode"] == "crop")
    z = {route: value[..., 0, :, :] for route, value in panel["z"].items()}
    ends = {route: value[..., 2, :] for route, value in z.items()}
    true_geometry = ((l2(ends["AB"], ends["BA"]) <= tau)
                     & (np.minimum(l2(ends["AB"], ends["AH"]), l2(ends["BA"], ends["BH"])) > tau)).all(axis=1)
    acoustic, _ = qualified_acoustics(cache / "test/acoustic.csv")
    common_gate = np.array([all(acoustic[basis]) for basis in panel["bases"]]) & true_geometry
    train_x, train_y, ids, *_ = (value.cpu().numpy() for value in train_dataset(open_split(JASS, cache / "train")))
    shifts = [(train_y[ids == i] - train_x[ids == i]).mean(0, dtype=np.float64) for i in (0, 1)]
    pred = z["HH"][..., 0, :] + shifts[0] + shifts[1]
    pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-12)
    additive_l2 = np.maximum(l2(pred, ends["AB"]), l2(pred, ends["BA"]))
    write_rows(run / "tables/jass_hubert_true_intermediate.csv",
               true_intermediate(frozen, held, {"iu": {"tau": tau, "qualified": bool(true_geometry.mean() >= .75)}}))
    return dict(n=len(common_gate), passes_both=int(common_gate.sum()),
                additive_hits=int((additive_l2 <= tau).all(axis=1).sum()),
                additive_end_l2_p50=float(np.median(additive_l2)))


def report(run):
    tables = run / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(PRAAT.read_bytes())
    pilot, windows = probes(run, cfg)
    plot(windows, run)
    sources = {
        "praat_initial_cal": LOCAL / "h4-praat-routes/cal/acoustic.csv",
        "praat_second_cal": LOCAL / "h4-praat-routes-v1/cal/acoustic.csv",
        "jass_cal": LOCAL / "h4-artisynth-panel/cal/acoustic.csv",
        "jass_test": LOCAL / "h4-artisynth-panel/test/acoustic.csv",
    }
    stat = {}
    for key, source in sources.items():
        if source.is_file():
            _, stat[key] = qualified_acoustics(source)
            shutil.copyfile(source, tables / f"{key}.csv")
    praat = open_split(PRAAT, LOCAL / "h4-praat-routes-v1/cal")
    write_rows(tables / "praat_hubert_calibration.csv", observe(praat, cfg["threshold"]))
    jass = LOCAL / "h4-artisynth-run"
    for source in (jass / "tables").glob("*.csv"):
        shutil.copyfile(source, tables / f"jass_hubert_{source.name}")
    for filename in ("frozen.json", "decision.json"):
        source = jass / "results" / filename
        if source.is_file():
            destination = run / "results" / f"jass_hubert_{filename}"
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, destination)
    diagnostics = jass_diagnostics(run, jass)
    save_json(run / "results/summary.json", dict(acoustic=stat, single_basis=pilot, jass_diagnostics=diagnostics))


def record(run, commit):
    data = []
    attached = ("praat7003.zip", "praat7003/Praat.exe", "TADAver0982.zip", "artisynth_core_3.9.zip",
                "artisynth39/artisynth_core/lib/jass.jar", "artisynth-tube/story_tubeshapes.txt",
                "tube-a-tick.wav", "tube-a-kick.wav")
    for name in attached:
        path = EXTERNAL / name
        data.append(dict(id=path.relative_to(ROOT).as_posix(), sha256=sha256(path)))
    for folder in ("h4-praat-routes/cal", "h4-praat-routes-v1/train", "h4-praat-routes-v1/cal",
                   "h4-artisynth-panel/train", "h4-artisynth-panel/cal", "h4-artisynth-panel/test"):
        for filename in ("states.json", "provenance.json", "encoding.json"):
            path = LOCAL / folder / filename
            if path.is_file():
                data.append(dict(id=path.relative_to(ROOT).as_posix(), sha256=sha256(path)))
    for route in ROUTES:
        casy = LOCAL / "h4-tada-routes-v1" / route
        paths = [*sorted(casy.glob("*.csv")), casy / f"{route}.wav",
                 *(LOCAL / f"h4-artisynth-routes/{solver}/{route}.wav" for solver in ("kelly", "webster"))]
        data.extend(dict(id=p.relative_to(ROOT).as_posix(), sha256=sha256(p)) for p in paths)
    cfg = json.loads(JASS.read_bytes())
    praat_parts = json.loads(PRAAT.read_bytes())["splits"]
    split_specs = [praat_parts[key] for key in ("smoke", "train", "cal")] + list(cfg["splits"].values())
    seeds = sorted({*cfg["train_seeds"], 274201, 274207, 274209, 274021, 274027,
                    *(seed for part in split_specs for seed in (part["seed"], *part["noise"]))})
    save_json(run / "manifest.json", dict(schema_version=1, run_id=run.name, status="completed",
              kind="model_evaluation", created_utc=utc_now(), code=dict(
                  repository="https://github.com/Cogniscy/AWM_test", commit=commit, dirty=False, source_files={}),
              environment=environment() | {"praat_synthesis": "7.0.03 Windows x64v3", "octave": "11.1.0 WSL Ubuntu 26.04",
                                          "java": "OpenJDK 25.0.5.1 WSL Ubuntu 26.04"},
              randomness=dict(seeds=seeds, note="Геометрии и шумы разделены по панелям. Обучение и калибровка предшествуют закрытой оценке JASS.",
                              split_settings={"praat": praat_parts, "jass": cfg["splits"], "predictors": cfg["train_seeds"]}),
              data=data, models=[dict(name="HuBERT-Soft", revision="hubert-soft-0d54a1f4",
                                     weights_sha256=cfg["encoder_sha256"])],
              commands=[f"commands.ps1 -Phase {phase}" for phase in ("praat", "preflight", "jass-train", "jass-test", "report")]
                       + [f"commands.ps1 -Phase record -Commit {commit}"], artifacts=artifact_inventory(run),
              reproducibility=dict(level="completed_stage_with_sources_and_exact_commands",
                                   limitations=["TubeTalker author demos only", "CASY preflight on one geometry",
                                                "JASS tests a tube-area proxy for the organ motions"],
                                   wavs="Regenerate locally, with per-WAV SHA256 in states.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--commit")
    args = cli.parse_args()
    if args.commit:
        record(args.run, args.commit)
    else:
        report(args.run)
