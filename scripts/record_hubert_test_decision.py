"""Record whether the registered HuBERT development conditions allow a closed test."""
from pathlib import Path
import csv
import json

from research_common import ROOT, save_json, sha256


def main():
    runs = ROOT/"experiments/runs"
    observer = runs/"2026-11-19_hubert-observer"
    rollout = runs/"2026-11-19_hubert-rollout"
    capacity = runs/"2026-11-19_hubert-capacity"
    out = runs/"2026-11-19_hubert-decision"
    protocol = ROOT/"configs/vtl_hidden_steps_v1.json"
    inputs = [(observer,"results/observer_gate.json"),(observer,"config.json"),
              (rollout,"results/design.json"),(capacity,"results/design.json"),(capacity,"tables/heatmap.csv")]
    for run,name in inputs:
        manifest = json.loads((run/"manifest.json").read_bytes())
        expected = next(r["sha256"] for r in manifest["artifacts"] if r["path"]==name)
        assert sha256(run/name)==expected
    assert json.loads((observer/"config.json").read_bytes())["protocol_sha256"]==sha256(protocol)
    gate = json.loads((observer/"results/observer_gate.json").read_bytes())
    assert json.loads((capacity/"results/design.json").read_bytes())["fit_count"]==27
    if gate["all_qualified"]:
        raise ValueError("A qualified measurement requires a separate candidate and power evaluation.")
    out.mkdir(parents=True,exist_ok=False)
    (out/"tables").mkdir()
    conditions = [
        ("C1","unverified","Measurement failed on true endpoints; absolute rollout hit rate unavailable."),
        ("C2","unverified","Wrong-action and source controls scored in embedding MSE only; acoustic selectivity unverified."),
        ("C3","unverified","Development bases and noise were held together; no confirmatory intervention transfer score."),
        ("C4","unverified","Hidden atoms and unseen composition scored in embedding MSE; no qualified acoustic rollout score.")]
    with (out/"tables/criteria.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["criterion","status","basis"])
        writer.writerows(conditions)
    save_json(out/"results/decision.json",dict(protocol_sha256=sha256(protocol),
              observer_qualified=gate["all_qualified"], acoustic_candidate=None, closed_test_opened=False,
              decision="indeterminate", domain="JD2 / LP, TCY / a,i,u / length 1 and 2",
              evidence="development only", H5="deferred"))
    save_json(out/"models.json",[])
    save_json(out/"data.json",[dict(id=run.name,path=(run/name).relative_to(ROOT).as_posix(),sha256=sha256(run/name))
                               for run,name in inputs])


if __name__=="__main__":
    main()
