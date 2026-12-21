"""Fresh JD2 sample for the conditional LoRA follow-up."""
import sys
import runpy
import geometry_panel as geo
from geometry_panel import ROOT, base, save_json, sha256, rb

WORK = base.CACHE/"geometry-lora"
BLIND = WORK/"blind"
RUN = ROOT/"experiments/runs/2026-12-21_geometry-lora"


if __name__=="__main__":
    if sys.argv[1]=="sources":
        geo.old.CFG["splits"]["blind"]["seed"] = 492123
        geo.old.BLIND = BLIND
        geo.old.generate()
        new = base.read_json(BLIND/"sources.json")
        for prior in (geo.BLIND,base.CACHE/"peft/blind"):
            prev = base.read_json(prior/"sources.json")
            for field in ("q","seeds"):
                def values(panel):
                    return {tuple(r[field]) for r in panel["records"]} if field=="q" else {
                        s for r in panel["records"] for s in r[field]}
                assert values(prev).isdisjoint(values(new))
    elif sys.argv[1]=="extract":
        import peft_extract as ex
        ex.WORK,ex.BLIND = WORK,BLIND
        ex.torch.manual_seed(492125)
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
