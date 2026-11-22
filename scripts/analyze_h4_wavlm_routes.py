"""Freeze speech encoder layer selection and audit intervention test controls."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from audit_h4_route_observability import table
from phoneme_embeddings.compositional import SharedPredictor
from research_common import artifact_inventory, environment, save_json, sha256, utc_now
from score_h4_hubert_routes import binomial_upper, ids, l2, observe, open_split, read_json, step, train_dataset, write_rows
from summarize_h4_contentvec_routes import paired_hits
from timing_matched import add_control


RUNS = Path("experiments/runs")
AUDIT = RUNS / "2026-11-21_h4-route-observability-audit"
CORPRES = RUNS / "2026-11-21_corpres-route-transfer"


def stamp(path):
    return {"path": path.as_posix(), "sha256": sha256(path)}


def select(protocol, cache, run):
    config = read_json(protocol)
    scoring = cache / "scoring_config.json"
    threshold = read_json(scoring)["threshold"]
    rows, files = [], []
    priorities = set(config.get("priority_families", ()))
    for layer in config["layers"]:
        folder = cache / f"l{layer}/cal"
        reference = observe(open_split(scoring, folder), threshold)
        rows.extend(dict(layer=layer, **r) for r in reference)
        files.extend(stamp(folder / f) for f in ("states.json","vectors.npz","provenance.json","encoding.json"))
    def rank(layer):
        crop = [r for r in rows if r["layer"] == layer and r["mode"] == "crop"]
        qualified = [r for r in crop if r["endpoint_qualified"]]
        return sum(r["family"] in priorities for r in qualified), len(qualified), sum(r["joint"] for r in crop), layer
    choice = max(config["layers"], key=rank)
    write_rows(run / "tables/layer_screen.csv", rows)
    ranking = [dict(layer=v, qualified=rank(v)[1], joint=rank(v)[2]) for v in config["layers"]]
    if priorities:
        for item in ranking:
            item["priority_qualified"] = rank(item["layer"])[0]
    save_json(run / "layer_selection.json", dict(layer=choice, config_sha256=sha256(protocol),
                                                calibration=files, ranking=ranking))
    print(f'Selected {config["repository"]} L{choice} using calibration only', flush=True)


def freeze_additive(scoring, data, layer):
    train = open_split(scoring, data / "train")
    x, y, code, *_ = (v.cpu().numpy() for v in train_dataset(train))
    shifts = np.stack([(y[code == i] - x[code == i]).mean(0, dtype=np.float64)
                       for i in range(2*len(train)+1)]).astype(np.float32)
    file = data / "additive_shifts.npy"
    np.save(file, shifts, allow_pickle=False)
    save_json(layer / "results/additive.json", dict(shifts=stamp(file), action_ids=list(range(len(shifts))),
                                                   train_pairs=len(x), scoring_sha256=sha256(scoring)))


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def observable(cal, test):
    physical = AUDIT / "tables/pre_action_waveforms.csv"
    manifest = read_json(AUDIT / "manifest.json")
    expected = next(a["sha256"] for a in manifest["artifacts"] if a["path"] == "tables/pre_action_waveforms.csv")
    if sha256(physical) != expected:
        raise ValueError("The shared waveform audit has changed")
    old = {(r["split"],r["family"]):int(r["identical_prefix"]) for r in table(physical)}
    rows, exceptions = [], set()
    for split, panel in (("cal",cal),("test",test)):
        for family, data in panel.items():
            hh = data["z"]["HH"][...,0,1,:]
            bh = data["z"]["BH"][...,0,1,:]
            identical = (hh == bh).all(-1)
            prefix = old[split,family]
            if prefix == identical.size or identical.all():
                exceptions.add(family)
            rows.append(dict(split=split,family=family,pairs=identical.size,
                             identical_prefix=prefix,identical_embeddings=int(identical.sum()),
                             maximum_l2=float(l2(hh,bh).max())))
    return rows, exceptions


def additive(shifts, test, reference, effect_ref, excluded, alpha):
    results, outcomes = [], {}
    for i, (family, data) in enumerate(test.items()):
        a,b = ids(i)
        z = {r:v[...,0,:,:] for r,v in data["z"].items()}
        x = z["HH"][...,0,:]
        out = unit(x + (shifts[a]+shifts[b]))
        ab, ba = (l2(out,z[r][...,2,:]) for r in ("AB","BA"))
        tau = reference[family]["tau"]
        end = (np.maximum(ab,ba) <= tau).all(axis=1)
        h0, h1 = (z[r][...,1,:] for r in ("HH","BH"))
        p0,p1 = (unit(h+shifts[a])-unit(h+shifts[-1]) for h in (h0,h1))
        y0,y1 = z["HA"][...,2,:]-z["HH"][...,2,:], z["BA"][...,2,:]-z["BH"][...,2,:]
        margin = (l2(p0,y1)**2+l2(p1,y0)**2) - (l2(p0,y0)**2+l2(p1,y1)**2)
        response = (margin>1e-10).all(axis=1)
        first_a, first_b = (l2(unit(x+shifts[action]),z[r][...,1,:]) for action,r in ((a,"AB"),(b,"BA")))
        for metric, success, eligible, threshold in (
                ("endpoint",end,reference[family]["qualified"],.75),
                ("effect",response,effect_ref[family] and family not in excluded,.50)):
            n, hits = len(success), int(success.sum())
            results.append(dict(family=family,metric=metric,qualified=eligible,n=n,hits=hits,
                                lower=1-binomial_upper(n-hits,n,alpha),upper=binomial_upper(hits,n,alpha),
                                threshold=threshold, order_hits=n,
                                first_hits=int((np.maximum(first_a,first_b)<=tau).all(1).sum()),
                                end_l2_p50=float(np.median(np.maximum(ab,ba)))))
            outcomes[family,metric] = dict(zip(data["bases"],success,strict=True))
    return results,outcomes


@torch.inference_mode()
def true_intermediate(frozen, test, refs):
    rows = []
    for info in frozen["models"]:
        if info["mode"] != "command":
            continue
        weights = Path(info["path"])
        if sha256(weights) != info["weights_sha256"]:
            raise ValueError("Predictor weights changed")
        width = int(info["width"])
        model = SharedPredictor(1024, 2*len(test)+1, width, depth=1).cuda().eval()
        model.load_state_dict(torch.load(weights, weights_only=True))
        for i,(family,panel) in enumerate(test.items()):
            ref = refs[family]
            a,b = ids(i)
            errors, predictions = [], []
            for route, action in (("AB",b),("BA",a)):
                z = panel["z"][route][...,0,:,:]
                intermediate = torch.as_tensor(z[...,1,:].reshape(-1,1024),device="cuda")
                answer = step(model,intermediate,action).cpu().numpy().reshape(z[...,2,:].shape)
                predictions.append(answer)
                errors.append(l2(answer,z[...,2,:]))
            maximum = np.maximum.reduce((*errors,l2(*predictions)))
            rows.append(dict(model=info["id"],family=family,qualified=ref["qualified"],n=len(maximum),
                             hits=int((maximum<=ref["tau"]).all(1).sum()),l2_p50=float(np.median(maximum))))
    return rows


def transfer_intermediate(scoring, data, run, folder, name):
    test = open_split(scoring,data/"test")
    decisions = table(folder/"tables/held_decisions.csv")
    refs = {r["family"]:dict(tau=float(r["tau"]),
                qualified=any(d["family"]==r["family"] and d["metric"]=="endpoint" and d["qualified"]=="True"
                              for d in decisions))
            for r in table(folder/"tables/held_reference.csv") if r["mode"]=="crop"}
    saved = read_json(run/"corpres/fit.json")["models"][name]["operators"]
    models = []
    for trial in saved:
        for mode, item in trial["jd2"].items():
            models.append(dict(mode="command", id=f'{mode}-{trial["width"]}-{trial["seed"]}',
                               width=trial["width"], path=item["path"], weights_sha256=item["sha256"]))
    rows = true_intermediate({"models":models},test,refs)
    write_rows(run/"corpres/tables/true_intermediate.csv",rows)


def audit(scoring, data, run, folder, layer_comparisons):
    calibrated,test = (add_control(scoring,data,split) for split in ("cal","test"))
    visible, excluded = observable(calibrated,test)
    write_rows(run / "tables/observability.csv",visible)
    tables = folder / "tables"
    original = table(tables / "timing_matched_effects.csv")
    corrected = []
    for row in original:
        row = dict(row)
        if row["family"] in excluded:
            row.update(qualified=False,decision="unidentifiable_input")
        corrected.append(row)
    write_rows(run / "tables/effect_decisions.csv",corrected)
    end = [r for r in table(tables/"held_decisions.csv") if r["input"]=="command" and r["metric"]=="endpoint"]
    timing = table(tables/"timing_matched_reference.csv")
    effect_ref = {k:all(r["qualified"]=="True" for r in timing if r["family"]==k) for k in test}
    refs = {r["family"]:dict(tau=float(r["tau"]),
                qualified=any(t["family"]==r["family"] and t["qualified"]=="True" for t in end))
            for r in table(tables/"held_reference.csv") if r["mode"]=="crop"}
    alpha = read_json(folder/"results/decision.json")["alpha_per_bound"]
    fit = read_json(folder/"results/additive.json")
    file = Path(fit["shifts"]["path"])
    if sha256(file) != fit["shifts"]["sha256"] or sha256(scoring) != fit["scoring_sha256"]:
        raise ValueError("Additive control was changed after freezing")
    scores, baseline = additive(np.load(file),test,refs,effect_ref,excluded,alpha)
    write_rows(run / "tables/additive.csv",scores)
    frozen = read_json(folder/"results/frozen.json")
    write_rows(run/"tables/true_intermediate.csv",true_intermediate(frozen,test,refs))
    outcomes = paired_hits(tables)
    comparisons = []
    for metric, group in (("endpoint",end),("effect",[r for r in corrected if r["input"]=="command"])):
        for item in group:
            if item["qualified"] != "True":
                continue
            family,model = item["family"],item["model"]
            own = outcomes[family,metric,"command",model]
            for mode in ("no_action","family","donor","additive"):
                control = model if mode=="donor" else model.replace("command",mode,1)
                other = baseline[family,metric] if mode=="additive" else outcomes[family,metric,mode,control]
                if own.keys() != other.keys():
                    raise ValueError("Control differs in held evaluation bases")
                wins = sum(v and not other[k] for k,v in own.items())
                losses = sum(other[k] and not v for k,v in own.items())
                p = sum(math.comb(wins+losses,k) for k in range(wins,wins+losses+1))/2**(wins+losses)
                comparisons.append(dict(metric=metric,family=family,model=model,control=mode,wins=wins,losses=losses,
                                        p_adjusted=min(1.,p*9*4*2*4*layer_comparisons)))
    if comparisons:
        write_rows(run/"tables/paired_controls.csv",comparisons)
    rejected_c1 = {e["model"] for e in end if e["decision"]=="reject"}
    rejected_c2 = {e["model"] for e in corrected if e["input"]=="command" and e["decision"]=="reject"}
    models = {e["model"] for e in end}
    save_json(run/"decision.json",dict(operators=len(models),effect_unidentifiable=sorted(excluded),
             c1_families=[k for k,v in refs.items() if v["qualified"]],
             c2_families=[k for k in test if effect_ref[k] and k not in excluded],
             rejected_c1=sorted(rejected_c1),rejected_c2=sorted(rejected_c2),
             unresolved=sorted(models-rejected_c1-rejected_c2)))


def record(protocol, cache, run, folder, commit, corpres_cache):
    cfg = read_json(protocol)
    tag = cfg.get("name", "wavlm")
    selected = read_json(run/"layer_selection.json")
    used = [protocol,Path(cfg["route_config"]),cache/"scoring_config.json",AUDIT/"manifest.json",
            RUNS/"2026-11-21_h4-hubert-continuous-routes/manifest.json",
            CORPRES/"manifest.json",corpres_cache/"tokens.json",corpres_cache/"waveforms.npy",
            corpres_cache/f"{tag}.npy"]
    checkpoint = Path(cfg["checkpoint"])
    used.extend(checkpoint.parent / name for name in cfg["release_files"])
    models = [dict(id=cfg["repository"], revision=cfg["revision"],weights_sha256=cfg["checkpoint_sha256"],
                   path=checkpoint.as_posix(),source=f'https://huggingface.co/{cfg["repository"]}/resolve/{cfg["revision"]}/{checkpoint.name}')]
    scored_layers = dict.fromkeys((folder.name,"l24")) if tag == "wavlm" else (folder.name,)
    for name in scored_layers:
        data = cache / name
        used.extend(data/split/f for split in ("train","cal","test","late-a/cal","late-a/test")
                    for f in ("states.json","vectors.npz","provenance.json","encoding.json"))
        fit = read_json(run/name/"results/frozen.json")
        models.extend(dict(m, id=f'{name}-{m["id"]}', revision=commit) for m in fit["models"])
    corp = read_json(run/"corpres/fit.json")
    natural = corp["models"][tag]
    for trial in natural["readouts"]:
        models.append(dict(id=f'corpres-readout-{trial["seed"]}', revision=commit,
                           weights_sha256=trial["sha256"], path=trial["path"]))
    for trial in natural["operators"]:
        for domain in ("real","jd2"):
            for mode,w in trial[domain].items():
                tag = f'corpres-{domain}-{mode}-{trial["width"]}-{trial["seed"]}'
                models.append(dict(id=tag,revision=commit,weights_sha256=w["sha256"],path=w["path"]))
    for model in models:
        if sha256(Path(model["path"])) != model["weights_sha256"]:
            raise ValueError(f'Model weights do not match the run record: {model["id"]}')
    inputs = [stamp(p) for p in used] + selected["calibration"]
    inputs += corp["training_inputs"] + read_json(run/"corpres/evaluation_inputs.json")
    save_json(run/"manifest.json",dict(schema_version=1,run_id=run.name,kind="model_evaluation",status="completed",
             created_utc=utc_now(),code=dict(repository="https://github.com/Cogniscy/AWM_test",commit=commit,
                                           dirty=False,source_files={}),environment=environment(),
             randomness=dict(seeds=[17,42,2026,272211],note="Paired CORPRES and JD2 seeds, matched geometry and fixed noises."),
             data=[dict(id=r["path"],sha256=r["sha256"]) for r in {r["path"]:r for r in inputs}.values()],models=models,
             commands=(run/"commands.ps1").read_text(encoding="utf-8").splitlines(),artifacts=artifact_inventory(run),
             reproducibility=dict(level="completed_stage_with_sources_and_exact_commands",cache=cache.as_posix(),
                limitations=["Reuse of the previously benchmarked JD2 panel.", "Frozen speech encoder and external operators."])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("select","freeze","audit","transfer-intermediate","record"),required=True)
    for key in ("config","cache","run"):
        parser.add_argument("--" + key,type=Path,required=True)
    parser.add_argument("--corpres-cache",type=Path,default=Path("local-data/corpres-route-transfer"))
    parser.add_argument("--commit")
    parser.add_argument("--layer",type=int)
    args = parser.parse_args()
    if args.phase=="select":
        select(args.config,args.cache,args.run)
    else:
        config = read_json(args.config)
        name = config.get("name", "wavlm")
        chosen = read_json(args.run/"layer_selection.json")["layer"]
        layer = f'l{args.layer if args.layer is not None else chosen}'
        scoring = args.cache/"scoring_config.json"
        if args.phase=="freeze":
            freeze_additive(scoring,args.cache/layer,args.run/layer)
        elif args.phase=="audit":
            overview = args.run if layer == f"l{chosen}" else args.run/"literature"
            audit(scoring,args.cache/layer,overview,args.run/layer,layer_comparisons=2 if name == "wavlm" and chosen != 24 else 1)
        elif args.phase=="transfer-intermediate":
            transfer_intermediate(scoring,args.cache/layer,args.run,args.run/layer,name)
        else:
            record(args.config,args.cache,args.run,args.run/layer,args.commit,args.corpres_cache)
