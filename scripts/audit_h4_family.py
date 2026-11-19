"""Simultaneous one-sided audit of fixed H4 model/requirement hit probabilities.

Uses independently sampled bases within preregistered categories. Noise repeats,
model fits, routes and observers reused on a base are never treated as extra
independent units. The family correction includes unqualified measurements.
"""
import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from research_common import save_json, sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unique(values, label):
    if not values or len(set(values))!=len(values):
        raise ValueError(f"Expected a nonempty list of distinct {label}")


def validate_design(config, gates, bases):
    models=config["models"]
    unique(models,"model IDs")
    seeds=[int(s) for s in config["noise_seeds"]]
    unique(seeds,"noise seeds")
    if len(models)!=27 or len(seeds)!=2 or config["alpha"]!=.05 or config["min_hit_rate"]!=.75:
        raise ValueError("This audit requires 27 fixed models, two noises, alpha .05 and threshold .75")
    requirements=config["requirements"]
    unique([r["id"] for r in requirements],"requirement IDs")
    counts=Counter(bases.values())
    for r in requirements:
        unique(r["categories"],"categories within requirement "+r["id"])
        if not all(counts[c]>0 for c in r["categories"]):
            raise ValueError(f"Missing preregistered category in {r['id']}")
        if not r["domain"] or not r["metric"] or not r["route"] or not math.isfinite(r["tau"]) or r["tau"]<=0:
            raise ValueError(f"Invalid requirement {r['id']}")
        if type(gates.get(r["qualification_id"])) is not bool:
            raise ValueError(f"Expected an explicit Boolean for gate {r['qualification_id']}")


def summarize_strata(base_means, alpha, family_size):
    """Return an equal-stratum mean and additive weighted Hoeffding radius."""
    n_strata=len(base_means)
    n=[len(v) for v in base_means]
    if not n or min(n)<1:
        raise ValueError("A registered category has no eligible bases")
    mean=sum(sum(v)/len(v) for v in base_means)/n_strata
    # b_i - a_i = 1/(C*n_c) for a bounded [0,1] cluster mean.
    weight_sq_sum=sum(1/count for count in n)/(n_strata*n_strata)
    radius=math.sqrt(.5*math.log(family_size/alpha)*weight_sq_sum)
    return mean,radius,min(1.,mean+radius)


def audit(config,gates,bases,predictions):
    validate_design(config,gates,bases)
    models=config["models"]
    seeds=set(map(int,config["noise_seeds"]))
    requirements=config["requirements"]
    family_size=len(models)*len(requirements)
    lookup=defaultdict(list)
    for r in requirements:
        for c in r["categories"]:
            lookup[r["metric"],r["route"],c].append(r)
    paired={}
    truth_reference={}
    for row in predictions:
        if row.get("control","") not in ("","native"):
            continue
        key=(row["metric"],row["route"],row["category"])
        if key not in lookup:
            continue
        model,base,noise=row["model"],row["base"],int(row["noise"])
        if model not in models or base not in bases or bases[base]!=key[2] or noise not in seeds:
            raise ValueError(f"Unregistered native observation {(key,model,base,noise)}")
        unit=(*key,base,noise)
        if (model,unit) in paired:
            raise ValueError(f"Duplicate native observation {(model,unit)}")
        truth,pred=float(row["truth"]),float(row["pred"])
        if not math.isfinite(truth) or not math.isfinite(pred):
            raise ValueError(f"Nonfinite native observation {(model,unit)}")
        prior=truth_reference.setdefault(unit,truth)
        if not math.isclose(prior,truth,rel_tol=1e-10,abs_tol=1e-10):
            raise ValueError(f"Changed target across models {unit}")
        paired[model,unit]=abs(pred-truth)
    table=[]
    for req in requirements:
        rid=req["id"]
        strata=req["categories"]
        members=[[b for b,c in bases.items() if c==category] for category in strata]
        expected=2*sum(map(len,members))
        qual=gates[req["qualification_id"]]
        for model in models:
            counts=[]
            observed=0
            for category,group in zip(strata,members):
                cluster=[]
                for base in group:
                    errors=[paired.get((model,(req["metric"],req["route"],category,base,n))) for n in seeds]
                    observed+=sum(v is not None for v in errors)
                    if all(v is not None for v in errors):
                        cluster.append(sum(v<=req["tau"] for v in errors)/2)
                counts.append(cluster)
            record=dict(requirement=rid,domain=req["domain"],model=model,metric=req["metric"],
                        route=req["route"],categories=",".join(strata),tau=req["tau"],
                        qualified=qual,expected_bases=expected//2,complete_bases=sum(map(len,counts)),
                        expected_rows=expected,observed_rows=observed,family_size=family_size,
                        alpha=config["alpha"],threshold=config["min_hit_rate"],
                        hit_rate=None,radius=None,upper=None,rejected=False,status="unqualified")
            if qual and observed!=expected:
                record["status"]="incomplete"
            elif qual:
                mean,radius,upper=summarize_strata(counts,config["alpha"],family_size)
                rejected=upper<config["min_hit_rate"]
                record.update(hit_rate=mean,radius=radius,upper=upper,rejected=rejected,
                              status="fails_threshold" if rejected else "unresolved_by_upper_bound")
            table.append(record)
    decisions=[]
    domains=sorted({r["domain"] for r in requirements})
    for domain,model in itertools.product(domains,models):
        rows=[r for r in table if r["domain"]==domain and r["model"]==model]
        failures=[r["requirement"] for r in rows if r["rejected"]]
        decisions.append(dict(domain=domain,model=model,total=len(rows),
                              qualified_complete=sum(r["upper"] is not None for r in rows),
                              rejected=bool(failures),failed_requirements=",".join(failures)))
    family={}
    for domain in domains:
        rows=[r for r in decisions if r["domain"]==domain]
        family[domain]=dict(fixed_models=len(rows),models_rejected=sum(r["rejected"] for r in rows),
            all_fixed_models_rejected=all(r["rejected"] for r in rows),
            models_with_evaluable_test=sum(r["qualified_complete"]>0 for r in rows))
    return table,decisions,family


def self_check():
    """Use imbalanced strata, repeated noises and an exactly enumerable null."""
    models=[f"fixture-{j}" for j in range(27)]
    req=dict(id="a-i",domain="original",metric="amplitude",route="one",categories=["a","i"],tau=.5,qualification_id="m")
    cfg=dict(models=models,noise_seeds=[11,13],alpha=.05,min_hit_rate=.75,
             requirements=[req,{**req,"id":"u","domain":"conditional_u","categories":["u"],"qualification_id":"u"}])
    # Two-thirds of bases are i. Their two repeats are identical (perfectly dependent).
    bases={**{f"a{b}":"a" for b in range(90)},**{f"i{b}":"i" for b in range(180)},"u0":"u"}
    rows=(dict(model=model,category=c,base=b,route="one",metric="amplitude",noise=n,
               truth=0,pred=0 if c=="i" else 1)
          for model,(b,c),n in itertools.product(models,bases.items(),cfg["noise_seeds"]))
    table,decisions,family=audit(cfg,{"m":True,"u":False},bases,rows)
    row=next(r for r in table if r["domain"]=="original")
    # 90 bases each with weight 1/180; 180 bases each with weight 1/360.
    v=90*(1/180)**2+180*(1/360)**2
    manual=.5+math.sqrt(-math.log(.05/54)*v/2)
    assert abs(row["upper"]-manual)<1e-14 and row["hit_rate"]==.5
    assert family["original"]["models_rejected"]==27
    assert family["conditional_u"]["models_with_evaluable_test"]==0
    assert not any(r["rejected"] for r in decisions if r["domain"]=="conditional_u")
    # Independent check: enumerate a bounded Bernoulli example at the null boundary.
    n=40
    p=.75
    full=sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)
             if summarize_strata([[1]*k+[0]*(n-k)],.05,54)[2]<p)
    assert 0<full<=.05/54
    print("Family audit checks passed: paired noise repeats, unequal strata, exact binomial tail and failed gate.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check",action="store_true")
    for name in ("protocol","qualification","predictions","bases","out"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.self_check:
        self_check()
        return
    if any(v is None for v in (args.protocol,args.qualification,args.predictions,args.bases,args.out)):
        parser.error("Audit requires --protocol, --qualification, --predictions, --bases and --out")
    config=read_json(args.protocol)["family_audit"]
    gates=read_json(args.qualification)["qualifications"]
    source=read_json(args.bases) if args.bases.suffix.lower()==".json" else csv_rows(args.bases)
    bases={}
    for row in source:
        if row["base"] in bases:
            raise ValueError(f"Duplicate base {row['base']}")
        bases[row["base"]]=row["category"]
    table,decisions,family=audit(config,gates,bases,csv_rows(args.predictions))
    args.out.mkdir(exist_ok=True,parents=True)
    write_csv(args.out/"requirements.csv",table)
    write_csv(args.out/"models.csv",decisions)
    save_json(args.out/"decision.json",dict(domains=family,
              total_comparisons_for_bonferroni=len(table),alpha=config["alpha"],
              per_comparison_alpha=config["alpha"]/len(table),minimum_hit_probability=config["min_hit_rate"],
              fixed_noise=config["noise_seeds"],method="one-sided weighted Hoeffding bounds and Bonferroni",
              sha256={k:sha256(getattr(args,k)) for k in ("protocol","qualification","predictions","bases")}))


if __name__=="__main__":
    main()
