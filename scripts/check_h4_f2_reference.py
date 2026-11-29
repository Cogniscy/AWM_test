"""Check closed JD2 scoring with a privileged analytic intervention oracle."""

import itertools
from pathlib import Path

import numpy as np

from audit_h4_family import csv_rows
from h4_resonance import API, VocalTractLab, physical_f2
from research_common import save_json, sha256
from score_h4_hubert_routes import read_json, write_rows
from test_contentvec_l0_f2 import RUN, ROUTES, PATHS


def verify():
    config = read_json(RUN/"config.json")
    summary = read_json(RUN/"results/summary.json")
    for name,key in [("VocalTractLabApi.dll","dll_sha256"),("JD2.speaker","speaker_sha256")]:
        if sha256(API/name)!=summary[key]:
            raise ValueError("Unregistered tract model or simulator")
    controls = ("LP","TCY","JA")
    source = read_json(RUN/"results/bases.json")
    coordinates = [config["parameter_indices"][name] for name in controls]
    steps = [config["base_step"][name] for name in controls]
    real = {(r["base"],tuple(r["flags"])):r["q"] for r in read_json(RUN/"results/states.json")}
    vtl = VocalTractLab(API)
    result = []
    try:
        for row, name in itertools.product(source,PATHS):
            q = np.asarray(row["q"])
            before = physical_f2(vtl,q)
            target = q.copy()
            flags = [0]*len(controls)
            for action in ROUTES[name]:
                target[coordinates[action]] += steps[action]
                flags[action] += 1
            measured_q = np.asarray(real[row["base"],tuple(flags)])
            error = abs(physical_f2(vtl,target)-physical_f2(vtl,measured_q))
            result.append(dict(base=row["base"],category=row["category"],route=name,
                               predicted_shift=physical_f2(vtl,target)-before,
                               max_geometry_error=float(np.max(abs(target-measured_q))),f2_error=error))
    finally:
        vtl.close()
    write_rows(RUN/"tables/geometry_oracle.csv",result)
    save_json(RUN/"results/geometry_oracle.json",dict(bases=len(source),comparisons=len(result),
              max_geometry_error=max(r["max_geometry_error"] for r in result),
              max_f2_error=max(r["f2_error"] for r in result),
              interpretation="privileged geometry-based positive control; not an acoustic encoder"))
    stored = list(csv_rows(RUN/"tables/f2_per_pair.csv"))
    sensitivity = []
    for route,model,tau in itertools.product(PATHS,("variable","no_action","actual_end","category_median"),
                                               (5,15,25,40,60,80,100)):
        errors = np.asarray([float(r["absolute_error"]) for r in stored if r["route"]==route and r["model"]==model])
        sensitivity.append(dict(route=route,model=model,tolerance_hz=tau,
                                rate=float(np.mean(errors<=tau)),n_noise_trials=len(errors)))
    write_rows(RUN/"tables/tolerance_sensitivity.csv",sensitivity)


if __name__ == "__main__":
    verify()
