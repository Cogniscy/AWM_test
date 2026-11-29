"""Score matched responses, free compositions and true-intermediate diagnostics."""

import argparse
import csv
from pathlib import Path

import numpy as np

from h4_atomic_forecast import checked, parse_doses, per_route, taylor_step
from h4_atomic_panel import CACHE, CONFIG, ORIGIN, grid, protocol_digest, read_json, read_protocol
from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, save_json, sha256


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w",encoding="utf-8",newline="") as stream:
        w = csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def truth_matrix(raw, route):
    t, l = route["tcy"], route["lp"]
    doses = parse_doses(raw)
    b, a, c, ac = (raw["f2"][:,doses.index(d)] for d in (ORIGIN,(t,0),(0,l),(t,l)))
    return np.stack((a-b,c-b,ac-a,ac-c),axis=-1)


def interval_status(lo, hi, limit, enough):
    if not enough:
        return "insufficient_coverage"
    if lo > limit:
        return "passes"
    if hi < limit:
        return "fails"
    return "inconclusive"


class ClusterIntervals:
    def __init__(self, blocks, cfg, count):
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        self.subsets = [np.flatnonzero([b["category"]==cat for b in blocks]) for cat in cfg["categories"]]
        self.draws = [rng.multinomial(len(index), np.full(len(index),1/len(index)),
                                      size=cfg["bootstrap_reps"]).astype(np.float32)
                      for index in self.subsets]
        self.alpha = 0.05 / (2*count)

    def summarize(self, x, floor, bounds):
        totals, center, samples = [], [], []
        for ix, boots in zip(self.subsets,self.draws,strict=True):
            y = x[ix]
            okay = np.isfinite(y)
            n = int(okay.sum())
            totals.append(n)
            if not n:
                continue
            center.append(float(y[okay].mean()))
            divisor = boots@okay.astype(np.float32)
            numerator = boots@np.where(okay,y,0).astype(np.float32)
            samples.append(np.divide(numerator,divisor,out=np.full(len(divisor),np.nan),where=divisor>0))
        if len(center)!=len(self.subsets):
            return dict(value="", lower="", upper="", n=sum(totals), by_category="/".join(map(str,totals)),
                        decision="insufficient_coverage", minimum=floor)
        value = float(np.mean(center))
        pooled = np.mean(samples, axis=0)
        valid = np.isfinite(pooled)
        if valid.mean() < 1-self.alpha or np.nanstd(pooled) < 1e-12:
            # Conservative bounded-mean fallback remains nondegenerate for all-zero or all-one rows.
            weights2 = sum(1/n for n in totals)/len(totals)**2
            radius = (bounds[1]-bounds[0])*np.sqrt(.5*weights2*np.log(1/self.alpha))
            lo, hi = max(bounds[0],value-radius), min(bounds[1],value+radius)
        else:
            lo, hi = map(float,np.quantile(pooled[valid],[self.alpha,1-self.alpha]))
        return dict(value=value,lower=float(lo),upper=float(hi),n=sum(totals),
                    by_category="/".join(map(str,totals)),decision=interval_status(lo,hi,floor,min(totals)>=8),
                    minimum=floor)


def row_for_units(x, blocks, matched=False):
    result = np.full(len(blocks),np.nan)
    for b, row in enumerate(blocks):
        if matched:
            if row["match"] is not None:
                result[b] = x[b]
        elif row["n"]:
            entries = x[row["first"]]
            if np.isfinite(entries).all():
                result[b] = float(np.mean(entries))
    return result


def match_values(cfg, blocks, estimate, physical):
    result = np.full(len(blocks),np.nan)
    for b, row in enumerate(blocks):
        if row["match"] is None:
            continue
        i,j = row["match"]["i"],row["match"]["j"]
        gap = physical[i]-physical[j]
        if not np.isfinite(gap) or abs(gap)<cfg["min_pair_effect_hz"]:
            continue
        p = estimate[i]-estimate[j]
        if not np.isfinite(p).all():
            continue
        correct = np.where(abs(p)<=1,.5,np.sign(p)==np.sign(gap))
        result[b] = correct.mean()
    return result


def per_route_metrics(cfg, route_index, root_states, blocks, target, pred, intermediates):
    tau = cfg["tolerance_hz"]
    target_end = target[:,0]+target[:,2]
    target_interaction = target_end-target[:,0]-target[:,1]
    units = {}
    errors = []
    for name, array in pred.items():
        x = array[:,:,route_index]
        actual = target[:,None]
        estimates = [x[...,0], x[...,1], x[...,0]+x[...,2], x[...,1]+x[...,3]]
        e = abs(x-actual)
        errors_order = [abs(f-target_end[:,None]) for f in estimates[2:]]
        disagree = abs(estimates[2]-estimates[3])
        finite = np.isfinite(e).all(axis=-1)
        for key, value, mask in [
            ("tcy", e[...,0]<=tau, np.isfinite(e[...,0])),
            ("lp", e[...,1]<=tau, np.isfinite(e[...,1])),
            ("composition", (errors_order[0]<=tau)&(errors_order[1]<=tau)&(disagree<=cfg["convergence_hz"]), finite),
            ("both_steps", (e<=tau).all(axis=-1), finite),
        ]:
            units[name,key] = row_for_units(np.where(mask,value,np.nan),blocks)
        for key, estimate, true in [("rank_tcy",estimates[0],target[:,0]), ("rank_lp",estimates[1],target[:,1]),
                                    ("rank_composition",.5*(estimates[2]+estimates[3]),target_end)]:
            units[name,key] = match_values(cfg,blocks,estimate,true)
        inter = .5*(estimates[2]+estimates[3])-estimates[0]-estimates[1]
        observed = abs(target_interaction)>=cfg["min_interaction_hz"]
        interaction_hit = np.where(observed[:,None]&finite,
                                   (abs(inter-target_interaction[:,None])<=tau)&
                                   (np.sign(inter)==np.sign(target_interaction[:,None])),np.nan)
        units[name,"interaction"] = row_for_units(interaction_hit,blocks)
        mids = intermediates[name][:,:,route_index] if name in intermediates else None
        truth_shown = mids is not None and not name.endswith("_swap")
        if truth_shown:
            e_mid = abs(mids[...,2:]-actual[...,2:])
            joint = (e[...,:2]<=tau).all(axis=-1)&(e_mid<=tau).all(axis=-1)
            units[name,"true_middle"] = row_for_units(np.where(finite&np.isfinite(e_mid).all(-1),joint,np.nan),blocks)
        for bi,b in enumerate(blocks):
            if b["n"] and not name.endswith("_swap"):
                i = b["first"]
                if not finite[i].all():
                    continue
                errors.append(dict(block=f'{b["category"]}-{b["block"]}',base=root_states[i]["id"],category=b["category"],
                                   model=name, truth_tcy=target[i,0], truth_lp=target[i,1],truth_final=target_end[i],
                                   truth_interaction=target_interaction[i],pred_tcy=float(estimates[0][i].mean()),
                                   pred_lp=float(estimates[1][i].mean()),pred_tl=float(estimates[2][i].mean()),
                                   pred_lt=float(estimates[3][i].mean()),pred_interaction=float(inter[i].mean()),
                                   tcy_mae=float(e[i,:,0].mean()),lp_mae=float(e[i,:,1].mean()),
                                   endpoint_mae=float(np.mean([value[i] for value in errors_order])),
                                   step2_mae=float(e[i,:,2:].mean()),order_gap=float(disagree[i].mean()),
                                   true_mid_step2_mae=float(e_mid[i].mean()) if truth_shown else ""))
    return units, errors


def comparisons(units, split):
    for model,key in units:
        if model.endswith("_swap"):
            continue
        yield model,key,"",units[model,key],(0,1)
    rival = {"acoustic":"label","acoustic_residual":"acoustic","acoustic_local":"acoustic","acoustic_logic":"acoustic",
             "acoustic_local_fallback":"acoustic","acoustic_logic_fallback":"acoustic",
             "local_full":"local_quadratic","local_quadratic":"local_linear",
             "directed_full":"directed_quadratic","directed_quadratic":"directed_linear",
             "acoustic_contentvec":"acoustic","acoustic_hubert":"acoustic",
             "contentvec":"label","hubert":"label"}
    for name in ("contentvec","hubert","acoustic_logic","acoustic_contentvec","acoustic_hubert"):
        rival[name+"_residual"] = "acoustic_residual" if name.startswith("acoustic_") else "label"
    for model,control in rival.items():
        for key in ("tcy","lp","composition","rank_tcy","rank_composition","interaction"):
            if (model,key) in units:
                yield model,key,control,units[model,key]-units[control,key],(-1,1)
    for model,key in units:
        if key not in ("rank_tcy","rank_composition") or model.endswith("_swap"):
            continue
        control = model+"_swap"
        if (control,key) in units:
            yield model,key,control,units[model,key]-units[control,key],(-1,1)


def bounds_floor(cfg, key, control):
    if control:
        return cfg["minimum_gain"]
    if key.startswith("rank"):
        return cfg["minimum_pair_score"]
    return cfg["minimum_hit_rate"]


def audit_splits(cfg, folder):
    composition = read_json(ROOT/"configs/h4_atomic_intervention_v1.json")
    vtl = VocalTractLab(ROOT/cfg["api"],cfg["speaker"])
    try:
        axes = [vtl.names.index(a) for a in cfg["actions"]]
        steps = (np.asarray(vtl.maximum)-np.asarray(vtl.minimum))[axes]/100
    finally:
        vtl.close()
    geometry, noise, summary = {}, {}, {}
    previous = ROOT/"experiments/runs/2026-11-29_contentvec-l0-f2-test/results/states.json"
    geometry.update({tuple(np.round(r["q"],8)):"prior_contentvec" for r in read_json(previous)})
    for phase in ("pilot","train","dev","qualification","test"):
        index = folder.parent/phase/"sources.json"
        if not index.is_file():
            continue
        rows = read_json(index)
        doses = grid(cfg if phase==folder.name else composition, phase)
        keyset = set()
        for r in rows["records"]:
            src = np.asarray(r["q"])
            for pair in doses:
                pose = src.copy()
                pose[axes] += steps*pair
                keyset.add(tuple(np.round(pose,8)))
        seeds = {int(n) for b in rows["blocks"] for n in b["seeds"]}
        if not keyset.isdisjoint(geometry) or not seeds.isdisjoint(noise) or len(seeds)!=2*len(rows["blocks"]):
            raise ValueError(f"Source or derived pose/noise overlap in {phase}")
        geometry.update(dict.fromkeys(keyset,phase))
        noise.update(dict.fromkeys(seeds,phase))
        summary[phase] = dict(derived_geometries=len(keyset), blocks=len(rows["blocks"]), noise_seeds=len(seeds))
    return summary


def panel_audit(cfg, folder, output):
    src = read_json(folder/"sources.json")
    targets = checked(folder,"targets")
    blocks = src["blocks"]
    audit = []
    for r in cfg["routes"]:
        physical = truth_matrix(targets,r)
        for cat in cfg["categories"]:
            bs = [b for b in blocks if b["category"]==cat]
            ids = [b["first"] for b in bs if b["n"]]
            offsets = physical[ids]
            pairs = [b["match"] for b in bs if b["match"]]
            p = physical[[m["i"] for m in pairs]]-physical[[m["j"] for m in pairs]]
            valid = np.isfinite(offsets).all(axis=-1)
            audit.append(dict(route=r["name"],category=cat,blocks=len(bs),recognized_bases=len(ids),
                         physical_complete=int(valid.sum()),acoustic_pairs=len(pairs),
                         valid_tcy_pairs=int(np.sum(np.isfinite(p[:,0])&(abs(p[:,0])>=cfg["min_pair_effect_hz"]))),
                         valid_lp_pairs=int(np.sum(np.isfinite(p[:,1])&(abs(p[:,1])>=cfg["min_pair_effect_hz"]))),
                         valid_final_pairs=int(np.sum(abs(p[:,0]+p[:,2])>=cfg["min_pair_effect_hz"])),
                         median_tcy_hz=float(np.nanmedian(abs(offsets[:,0]))),
                         median_lp_hz=float(np.nanmedian(abs(offsets[:,1]))),
                         median_interaction_hz=float(np.nanmedian(abs(offsets[:,2]-offsets[:,1]))),
                         informative_interaction=int(np.sum(abs(offsets[:,2]-offsets[:,1])>=cfg["min_interaction_hz"]))))
    qa = read_json(folder/"targets.json")
    table(output/"tables/coverage.csv",audit)
    table(output/"tables/target_qa.csv",qa["physics"])
    table(output/"tables/target_failures.csv",qa["failures"])
    table(output/"tables/matches.csv",[
          dict(category=b["category"],block=b["block"],src_candidates=b["candidate_count"],
               acoustically_valid=b["valid_count"],selected=b["n"],
               pair=(f'{b["match"]["i"]}/{b["match"]["j"]}' if b["match"] else ""),
               f2_gap=(b["match"]["source_f2_gap"] if b["match"] else ""),
               spectral=(b["match"]["spectral"] if b["match"] else ""),
               source_rejects=str(b["rejects"]),match_rejects=str(b["search"]))
          for b in blocks])
    save_json(output/"results/panel.json", dict(blocks=len(blocks),sources=len(y:=src["records"]),
              physical_states=len(qa["physics"]), failures=len(qa["failures"]),
              source_pcm=len(y)*2, qa_targets_sha256=qa["arrays"], source_sha256=src["arrays"],
              coverage=audit))
    return src,targets


def score(cfg, folder, output):
    src, targets = panel_audit(cfg,folder,output)
    lock = read_json(folder/"prediction_lock.json")
    if lock.get("routes") != cfg["routes"]:
        raise ValueError("Locked predictions come from a different route order")
    if lock["protocol_sha256"] != protocol_digest(cfg):
        raise ValueError("Scoring configuration differs from the one frozen with predictions")
    for name,digest in lock["files"].items():
        if sha256(folder/name)!=digest:
            raise ValueError("Prediction lock changed")
    if read_json(folder/"targets.json")["source_sha256"] != lock["files"]["sources.json"]:
        raise ValueError("Test targets do not belong to frozen sources")
    with np.load(folder/"predictions.npz") as archive:
        pred = dict(archive)
    later = {}
    if (folder/"intermediate.npz").exists():
        with np.load(folder/"intermediate.npz") as archive:
            later = dict(archive)
    measures, comparisons_out, pair_scores = [], [], []
    for k,r in enumerate(cfg["routes"]):
        truth = truth_matrix(targets,r)
        units, errors = per_route_metrics(cfg,k,src["records"],src["blocks"],truth,pred,later)
        measures.extend([dict(route=r["name"],**row) for row in errors])
        for model,key in units:
            if not key.startswith("rank"):
                continue
            for b,v in zip(src["blocks"],units[model,key],strict=True):
                if np.isfinite(v):
                    pair_scores.append(dict(route=r["name"],model=model,metric=key,category=b["category"],
                                            block=b["block"],score=v))
        comparisons_out.extend((r,model,key,control,x,bounds) for model,key,control,x,bounds
                               in comparisons(units,folder.name))
    intervals = ClusterIntervals(src["blocks"],cfg,len(comparisons_out))
    interaction = ClusterIntervals(src["blocks"],{**cfg,"categories":cfg["interaction_categories"]},
                                   len(comparisons_out)) if "interaction_categories" in cfg else intervals
    stats = []
    for r,model,key,control,x,bounds in comparisons_out:
        estimator = interaction if key=="interaction" else intervals
        summary = estimator.summarize(x,bounds_floor(cfg,key,control),bounds)
        if key in ("tcy","lp","composition","both_steps","true_middle"):
            n = np.fromstring(summary["by_category"],dtype=int,sep="/")
            if np.min(n/[len(a) for a in intervals.subsets]) < cfg.get("min_reference_coverage",.9):
                summary["decision"] = "insufficient_coverage"
        stats.append(dict(route=r["name"],scope=r["scope"],model=model,metric=key,control=control,**summary))
    table(output/"tables/intervals.csv",stats)
    table(output/"tables/errors_hz.csv",measures)
    table(output/"tables/pair_scores.csv",pair_scores)
    save_json(output/"results/scoring.json",dict(split=folder.name, comparisons=len(stats), alpha=intervals.alpha,
              bootstrap_reps=cfg["bootstrap_reps"], predictions_sha256=lock["files"]["predictions.npz"],
              weights_sha256=lock["weights_sha256"], intermediate_included=bool(later),
              disjoint_splits=audit_splits(cfg,folder)))


def probe_sensitivity(cfg, folder, output):
    src = read_json(folder/"sources.json")
    arrays = checked(folder,"sources")
    targets = checked(folder,"targets")
    with np.load(folder/"directional.npz") as extra:
        directed = extra["reaction"]
    ids = [b["first"] for b in src["blocks"] if b["n"]]
    base = arrays["reaction"][ids]
    comparison = []
    for route in cfg["routes"]:
        true = truth_matrix(targets,route)[ids]
        for name, kinds in (("symmetric",[base]*3),
                            ("directional",[directed[ids,0],directed[ids,1],directed[ids,1]])):
            for acc,q in zip(("local_linear","local_quadratic","local_full"),kinds,strict=True):
                forecast = per_route(q,None,route,lambda *args:taylor_step(acc,*args))
                mask = np.isfinite(forecast).all(1)&np.isfinite(true).all(1)
                forward = forecast[:,0]+forecast[:,2]
                reverse = forecast[:,1]+forecast[:,3]
                end = true[:,0]+true[:,2]
                error = np.maximum(abs(forward-end),abs(reverse-end))
                success = (error<=cfg["tolerance_hz"])&(abs(forward-reverse)<=cfg["convergence_hz"])
                comparison.append(dict(route=route["name"],probe=name,form=acc,expected=len(ids),
                                       valid=int(mask.sum()),endpoint_hits=int(success[mask].sum()),
                                       joint_hit_rate=float(success[mask].mean()),
                                       endpoint_median_hz=float(np.median(error[mask])),
                                       all_steps_hits=int(np.sum((abs(forecast[mask]-true[mask])<=cfg["tolerance_hz"]).all(1)))))
    table(output/"tables/dose_probe_controls.csv",comparison)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("audit","score","probes"))
    cli.add_argument("split")
    cli.add_argument("--protocol",type=Path,default=CONFIG)
    cli.add_argument("--cache",type=Path,default=CACHE)
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    jobs = {"audit":panel_audit,"score":score,"probes":probe_sensitivity}
    jobs[a.phase](read_protocol(a.protocol),a.cache/a.split,a.output)
