"""Reuse the JD2 sampler with a new seed, storage and overlap check."""
import sys
import peft_panel as old
from peft_panel import ROOT, base, sha256, save_json, rb

WORK = base.CACHE/"geometry"
RUN = ROOT/"experiments/runs/2026-12-21_geometry"
BLIND = WORK/"blind"


if __name__=="__main__":
    if sys.argv[1]=="sources":
        prior = base.read_json(old.BLIND/"sources.json")
        old.CFG["splits"]["blind"]["seed"] = 392123
        old.BLIND = BLIND
        old.generate()
        new = base.read_json(BLIND/"sources.json")
        for field in ("q","seeds"):
            def values(panel):
                return {tuple(r[field]) for r in panel["records"]} if field=="q" else {
                    s for r in panel["records"] for s in r[field]}
            assert values(prior).isdisjoint(values(new))
    elif sys.argv[1]=="extract":
        import peft_extract as ex
        ex.WORK,ex.BLIND = WORK,BLIND
        ex.torch.manual_seed(392125)
        ex.torch.set_num_threads(2)
        ex.torch.backends.cudnn.allow_tf32=False
        for key in ex.NAMES:
            ex.torch.backends.mha.set_fastpath_enabled(key!="wavjepa")
            ex.extract(key,["blind"])
            ex.gc.collect()
            ex.torch.cuda.empty_cache()
    elif sys.argv[1]=="outcomes":
        rb.BLIND,rb.RUN = BLIND,RUN
        rb.outcomes()
    else:
        raise ValueError(sys.argv[1])
