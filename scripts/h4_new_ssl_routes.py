"""Run calibration, fitted operators, and locked comparisons for new SSL encoders."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_h4_wavlm_routes import audit, freeze_additive, stamp, table
from encode_h4_new_ssl_routes import PROTOCOL, RECORDS, RUN, checkpoint_config, encode_splits, layer_path, model_release
from freeze_contentvec_route_effects import freeze as freeze_timing
from research_common import artifact_inventory, environment, save_json, sha256, utc_now
from score_h4_hubert_routes import evaluate, fit, l2, observe, open_split, quantile, read_json, write_rows
from timing_matched import add_control, evaluate as evaluate_effect, reference as effect_reference
from verify import audit as verify


def qualification(panel, threshold, frozen=None):
    rows = {}
    for family, values in panel.items():
        z = {route: x[..., 0, 1, :] for route, x in values["z"].items()}
        saved = frozen[family] if frozen else None
        pre_tau = (saved["pre_tau"] if saved else
                   quantile(np.concatenate([l2(z[r][:, 0], z[r][:, 1]) for r in ("HH", "BH")]), .90))
        middle_tau = (saved["middle_tau"] if saved else
                      {r: quantile(l2(z[r][:, 0], z[r][:, 1]), .90) for r in ("AB", "BA")})
        pre = (l2(z["HH"], z["BH"]) > pre_tau).all(axis=1)
        middle = (l2(z["AB"], z["BA"]) > max(middle_tau.values())).all(axis=1)
        effect = effect_reference(family, values, saved["effect"] if saved else None)
        rows[family] = dict(n=len(pre), pre_tau=pre_tau, pre_distinct=int(pre.sum()),
                            pre_qualified=bool(pre.mean() >= threshold),
                            middle_tau=middle_tau, middle_distinct=int(middle.sum()),
                            middle_qualified=bool(middle.mean() >= threshold), effect=effect,
                            response_qualified=bool(effect["qualified"] and pre.mean() >= threshold))
    return rows


def flat_reference(model, layer, split, qualified):
    return [dict(model=model, layer=layer, split=split, family=family, n=row["n"],
                 pre_tau=row["pre_tau"], pre_distinct=row["pre_distinct"], pre_qualified=row["pre_qualified"],
                 middle_ab_tau=row["middle_tau"]["AB"], middle_ba_tau=row["middle_tau"]["BA"],
                 middle_distinct=row["middle_distinct"], middle_qualified=row["middle_qualified"],
                 physical_interaction=row["effect"]["interaction_p50"], physical_noise=row["effect"]["noise_p90"],
                 latent_effect_distinct=row["effect"]["latent_effect_distinct"],
                 response_qualified=row["response_qualified"]) for family, row in qualified.items()]


def screen(protocol, key, run):
    cfg, cache, scoring, settings, _ = checkpoint_config(protocol, key)
    screen_cfg = cfg["screen"][key]
    layers = screen_cfg["layers"]
    threshold = settings["threshold"]
    rows, references, files, ranking = [], [], [], []
    for depth, layer in enumerate(layers):
        folder = layer_path(cache, layer)
        panel = add_control(scoring, folder, "cal")
        endpoints = observe(open_split(scoring, folder / "cal"), threshold)
        targets = qualification(panel, threshold)
        crop = [r for r in endpoints if r["mode"] == "crop"]
        endpoint_count = sum(r["endpoint_qualified"] for r in crop)
        response_count = sum(r["response_qualified"] for r in targets.values())
        ranking.append(dict(layer=layer, endpoints=endpoint_count, responses=response_count,
                            joint=sum(r["joint"] for r in crop), depth=depth, reference=targets))
        rows.extend(dict(model=key, layer=layer, **r) for r in endpoints)
        references.extend(flat_reference(key, layer, "cal", targets))
        files.extend(stamp(folder / split / filename) for split in ("cal", "late-a/cal") for filename in RECORDS)
    choices = ranking if screen_cfg.get("keep_both") else [
        max(ranking, key=lambda r: (r["endpoints"], r["joint"], r["depth"]))]
    write_rows(run / key / "tables/layer_screen.csv", rows)
    write_rows(run / key / "tables/calibration_input.csv", references)
    save_json(run / key / "selection.json", dict(model=key, protocol_sha256=sha256(protocol),
              scoring_sha256=sha256(scoring), inputs=files, ranking=ranking,
              selected=[r["layer"] for r in choices],
              eligible=[r["layer"] for r in choices if r["endpoints"] or r["responses"]]))
    print(key, [(r["layer"], r["endpoints"], r["responses"]) for r in ranking], flush=True)


def check_registered(protocol, scoring, summary):
    if (sha256(protocol) != summary["protocol_sha256"] or sha256(scoring) != summary["scoring_sha256"]
            or any(sha256(Path(r["path"])) != r["sha256"] for r in summary["inputs"])):
        raise ValueError("Protocol or calibration changed after selecting a layer")


def training(protocol, key, run):
    cfg, cache, scoring, _, _ = checkpoint_config(protocol, key)
    selection_path = run / key / "selection.json"
    selected = read_json(selection_path)
    check_registered(protocol, scoring, selected)
    if selected["eligible"]:
        encode_splits(protocol, key, selected["eligible"], ("train",))
    frozen = []
    for layer in selected["eligible"]:
        data, folder = layer_path(cache, layer), layer_path(run / key, layer)
        print(f"{key} {layer} fit", flush=True)
        snapshot = folder / "results/frozen.json"
        if not snapshot.is_file():
            fit(scoring, data, folder, data / "weights")
        freeze_timing(cache, run / key, [folder.name])
        freeze_additive(scoring, data, folder)
        frozen.extend(stamp(folder / "results" / file)
                      for file in ("frozen.json", "timing_calibration.json", "additive.json"))
    save_json(run / key / "freeze.json", dict(selection=stamp(selection_path),
              layers=selected["eligible"], comparison_slots=cfg["comparison_slots"], files=frozen))


def intermediate(tables, cal, held, endpoint_families):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in table(tables / "held_predictions.csv"):
        family, basis = row["family"], row["basis"]
        tau = cal[family]["middle_tau"]
        grouped[row["model"], row["input"], family][basis].append(
            float(row["intermediate_a"]) <= tau["AB"] and float(row["intermediate_b"]) <= tau["BA"])
    return [dict(model=model, input=mode, family=family,
                 qualified=family in endpoint_families and cal[family]["middle_qualified"] and held[family]["middle_qualified"],
                 n=len(rows), hits=sum(all(pair) for pair in rows.values()))
            for (model, mode, family), rows in grouped.items()]


def summarize_layer(folder, cal, held):
    stats = read_json(folder / "decision.json")
    mids = intermediate(folder / "tables", cal, held, stats["c1_families"])
    write_rows(folder / "tables/intermediate_calibrated.csv", mids)
    candidates = []
    tables = folder / "tables"
    pairs_path = tables / "paired_controls.csv"
    if stats["c1_families"] and stats["c2_families"] and pairs_path.is_file():
        endpoints = [r for r in table(tables / "held_decisions.csv")
                     if r["input"] == "command" and r["metric"] == "endpoint" and r["qualified"] == "True"]
        effects = [r for r in table(tables / "effect_decisions.csv")
                   if r["input"] == "command" and r["qualified"] == "True"]
        comparisons = table(pairs_path)
        for name in sorted({r["model"] for r in endpoints}):
            selected = [r for r in endpoints + effects if r["model"] == name]
            controls = [r for r in comparisons if r["model"] == name]
            mid = [r for r in mids if r["model"] == name and r["input"] == "command"
                   and r["family"] in stats["c1_families"]]
            if (all(r["decision"] == "support" for r in selected) and
                    len(controls) == 4*len(selected) and all(float(r["p_adjusted"]) < .05 for r in controls) and
                    all(r["qualified"] and r["hits"]/r["n"] >= .75 for r in mid)):
                candidates.append(name)
    return dict(**stats, replication_candidates=candidates)


def held_evaluation(protocol, key, run):
    _, cache, scoring, settings, _ = checkpoint_config(protocol, key)
    selection = read_json(run / key / "selection.json")
    frozen = read_json(run / key / "freeze.json")
    check_registered(protocol, scoring, selection)
    for item in [frozen["selection"], *frozen["files"]]:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Frozen comparison changed: {item['path']}")
    if frozen["layers"]:
        encode_splits(protocol, key, frozen["layers"], ("test", "late-a/test"))
    decisions = {}
    for entry in selection["ranking"]:
        layer = entry["layer"]
        if layer not in selection["selected"]:
            continue
        if layer not in frozen["layers"]:
            decisions[layer] = dict(status="no_qualified_calibration", replication_candidates=[])
            continue
        data, folder = layer_path(cache, layer), layer_path(run / key, layer)
        cal = entry["reference"]
        panel = add_control(scoring, data, "test")
        qualified = qualification(panel, settings["threshold"], cal)
        excluded = {f for f, row in qualified.items() if not row["pre_qualified"] or not cal[f]["pre_qualified"]}
        write_rows(folder / "tables/held_input.csv", flat_reference(key, layer, "test", qualified))
        torch.use_deterministic_algorithms(True)
        comparisons = frozen["comparison_slots"]
        evaluate(scoring, data, folder, comparisons)
        verify(scoring, data, folder)
        evaluate_effect(scoring, data, folder)
        audit(scoring, data, folder, folder, comparisons, excluded_families=excluded)
        decisions[layer] = dict(status="evaluated", **summarize_layer(folder, cal, qualified))
    save_json(run / key / "decision.json", decisions)
    print(key, {l: {k: v for k, v in d.items() if not k.startswith("rejected")}
                for l, d in decisions.items()}, flush=True)


def record(protocol, run, commit):
    cfg = read_json(protocol)
    paths = [protocol, Path(cfg["releases"]), Path(cfg["route_config"]), Path(cfg["source_manifest"]),
             Path("experiments/runs/2026-11-21_h4-route-observability-audit/manifest.json")]
    models = []
    for key in cfg["screen"]:
        release = model_release(cfg, key)
        directory = Path(release["directory"])
        checkpoint = directory / release["weights"]
        models.append(dict(id=release["name"], revision=release["revision"], path=checkpoint.as_posix(),
                           weights_sha256=release["files"][release["weights"]]))
        paths.extend(directory / file for file in release["files"] if directory / file != checkpoint)
        cache = Path(cfg["cache"]) / key
        paths.extend([cache / "scoring_config.json"])
        selected = read_json(run / key / "selection.json")
        paths.extend(Path(item["path"]) for item in selected["inputs"])
        for layer in selected["eligible"]:
            folder = layer_path(run / key, layer)
            fit_data = read_json(folder / "results/frozen.json")
            models.extend(dict(m, id=f'{key}-{layer}-{m["id"]}', revision=commit) for m in fit_data["models"])
            paths.extend(Path(item["path"]) for item in fit_data["inputs"])
            paths.append(Path(fit_data["means"]["path"]))
            paths.append(Path(read_json(folder / "results/additive.json")["shifts"]["path"]))
            for split in ("test", "late-a/test"):
                paths.extend(layer_path(cache, layer) / split / filename for filename in RECORDS)
    for model in models:
        if sha256(Path(model["path"])) != model["weights_sha256"]:
            raise ValueError(f"Weight mismatch: {model['path']}")
    base = read_json(Path(cfg["route_config"]))
    seeds = [*base["train_seeds"], *(x["seed"] for x in base["splits"].values()),
             *(v for x in base["splits"].values() for v in x["noise"])]
    commands_file = run / "commands.txt"
    command_rows = commands_file.read_text(encoding="utf-8").splitlines() if commands_file.is_file() else [
        "commands.ps1 -Phase development", "commands.ps1 -Phase train", "commands.ps1 -Phase held",
        "commands.ps1 -Phase figures", f"commands.ps1 -Phase record -Commit {commit}"]
    save_json(run / "manifest.json", dict(
        schema_version=1, run_id=run.name, kind="model_evaluation", status="completed", created_utc=utc_now(),
        code=dict(repository="https://github.com/Cogniscy/AWM_test", commit=commit, dirty=False, source_files={}),
        environment=environment(), randomness=dict(seeds=seeds, note="Same synthetic bases and noises; shared operator grid."),
        data=[dict(id=path.as_posix(), sha256=sha256(path)) for path in dict.fromkeys(paths)], models=models,
        commands=command_rows,
        artifacts=artifact_inventory(run), reproducibility=dict(level="completed_stage_with_sources_and_exact_commands",
          limitations=["A common JD2 panel studied previously with other encoders.", "One synthetic speaker; fixed command doses.",
                       "External operators trained on source-state one-step transitions."])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, default=PROTOCOL)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--phase", required=True, choices=("screen", "train", "held", "record"))
    cli.add_argument("--model")
    cli.add_argument("--commit")
    args = cli.parse_args()
    if args.phase == "record":
        if not args.commit or len(args.commit) != 40:
            cli.error("record requires the full source commit")
        record(args.protocol, args.run, args.commit)
    else:
        if args.model not in read_json(args.protocol)["screen"]:
            cli.error("a registered model is required")
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        {"screen": screen, "train": training, "held": held_evaluation}[args.phase](args.protocol, args.model, args.run)
