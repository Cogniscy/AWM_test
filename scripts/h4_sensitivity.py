"""Describe end-only unit normalization and proximity to the frozen F2 reference bank."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_h4_family import audit, csv_rows
from build_formal_b1_design import load_json
from evaluate_h4_physical import CAPACITY, FLAGS, ROUTES
from h4_action_specificity import panel_grid
from phoneme_embeddings.compositional import SharedPredictor
from replicate_vtl_tcy import distances
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv
from train_hubert_hidden_steps import rollout


FOCAL = "variable-128-17-native"


def normalization(family, gates, bases, predictions):
    """Use the registered base/noise weights for both readings of each prediction."""
    raw, _, _ = audit(family, gates, bases, csv_rows(predictions))
    normalized, _, _ = audit(family, gates, bases, (
        {**r, "pred":r["unit_norm_pred"]} for r in csv_rows(predictions)))
    results = []
    for a,b in zip(raw, normalized, strict=True):
        if (a["requirement"],a["model"],a["observed_rows"]) != (b["requirement"],b["model"],b["observed_rows"]):
            raise ValueError("Unmatched raw and normalized predictions")
        if a["qualified"] and a["observed_rows"] != a["expected_rows"]:
            raise ValueError(f"Incomplete sensitivity input for {a['requirement']} / {a['model']}")
        difference = None if a["hit_rate"] is None else 100*(b["hit_rate"]-a["hit_rate"])
        results.append(dict(requirement=a["requirement"],model=a["model"],metric=a["metric"],
                            route=a["route"],categories=a["categories"],tau=a["tau"],
                            qualified=a["qualified"],complete_bases=a["complete_bases"],rows=a["observed_rows"],
                            original_hit_rate=a["hit_rate"],unit_normalized_hit_rate=b["hit_rate"],
                            difference_pp=difference))
    return results


def nearest_distance(z,reference):
    return np.sqrt(distances(z.astype(float),reference).min(axis=1))


def support_summary(run, embeddings, bank, checkpoint):
    states, idx, keys, z = panel_grid(run, embeddings)
    if sha256(embeddings) != load_json(run/"results/encoded.json")["sha256"]:
        raise ValueError("Embedding archive fingerprint mismatch")
    with np.load(bank,allow_pickle=False) as f:
        reference = f["z"].astype(float)
    net = SharedPredictor(256,3,width=128,depth=1,conditional=True)
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    net.eval()
    torch.set_num_threads(2)
    src = [idx[b,n,(0,0,0)] for b,n in keys]
    categories = np.array([states[i]["category"] for i in src])
    x = torch.from_numpy(z[src])
    summary = []
    for route, path in ROUTES.items():
        flags = FLAGS["TCY" if route=="TCY" else "LP+TCY"]
        real = z[[idx[b,n,flags] for b,n in keys]]
        prediction = rollout(net,x,path).numpy()
        norms = np.linalg.norm(prediction,axis=1,keepdims=True)
        if (norms<=0).any() or not np.isfinite(norms).all():
            raise ValueError("Cannot normalize a zero or nonfinite prediction")
        real_d = nearest_distance(real,reference)
        for geometry,vectors in (("true_endpoint",real),("predicted",prediction),
                                 ("unit_normalized_prediction",prediction/norms)):
            dist = real_d if geometry=="true_endpoint" else nearest_distance(vectors,reference)
            length = np.linalg.norm(vectors,axis=1)
            for category in ("all","a","i","u"):
                mask = np.ones(len(keys),dtype=bool) if category=="all" else categories==category
                if not mask.any():
                    continue
                cutoff = float(np.quantile(real_d[mask],.9))
                summary.append(dict(model=FOCAL,route=route,category=category,geometry=geometry,
                                    n=int(mask.sum()),norm_median=float(np.median(length[mask])),
                                    distance_median=float(np.median(dist[mask])),
                                    distance_p90=float(np.quantile(dist[mask],.9)),true_distance_p90=cutoff,
                                    fraction_within_true_p90=float(np.mean(dist[mask]<=cutoff))))
    return summary,len(reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","embeddings","protocol"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    run, protocol = args.run, load_json(args.protocol)
    family = protocol["family_audit"]
    if FOCAL not in family["models"]:
        raise ValueError("The focal checkpoint must belong to the registered family")
    qualification = run/"results/joint_qualification.json"
    predictions = run/"tables/acoustic_predictions.csv"
    bases = {b["base"]:b["category"] for b in load_json(run/"results/bases.json")}
    rows = normalization(family,load_json(qualification)["qualifications"],bases,predictions)
    checkpoint = next(m for m in load_json(CAPACITY/"models.json") if m["id"]==FOCAL)
    ckpt_path = ROOT/checkpoint["relative_path"]
    f2 = protocol["instruments"]["resonance_hz"]
    reference = protocol.get("support_reference",f2)
    bank = ROOT/reference["path"]
    if sha256(bank)!=reference["sha256"] or sha256(ckpt_path)!=checkpoint["weights_sha256"]:
        raise ValueError("Frozen predictor or F2 instrument fingerprint mismatch")
    support,n_train = support_summary(run,args.embeddings,bank,ckpt_path)
    write_csv(run/"tables/normalization_sensitivity.csv",rows)
    write_csv(run/"tables/embedding_support.csv",support)
    save_json(run/"results/sensitivity.json",dict(
        analysis="descriptive_only",normalization="L2 of final predicted endpoint only; source unchanged",
        support="Euclidean distance to nearest real embedding in frozen F2 fit, by physical target route",
        n_reference_states=n_train,model=checkpoint,instrument=f2,support_reference=reference,protocol_sha256=sha256(args.protocol),
        embeddings_sha256=sha256(args.embeddings),predictions_sha256=sha256(predictions),
        qualification_sha256=sha256(qualification)))


if __name__=="__main__":
    main()
