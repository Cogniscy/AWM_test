"""Build directed articulator-control routes from explicit JD2 target recipes."""

import argparse
import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, environment, save_json, sha256

MOVES = {
    "jaw": "переставить челюсть",
    "lip_aperture": "изменить губную щель",
    "lip_protrusion": "изменить выступание губ",
    "tongue_tip": "переместить переднюю часть языка",
    "tongue_sides": "изменить положение краёв языка",
    "tongue_body": "переместить тело языка",
    "hyoid": "переместить подъязычную кость",
    "velum": "изменить носовой проход",
    "glottis": "перенастроить голосовую щель",
    "oral_timing": "изменить фазы ротового жеста",
    "hold": "изменить длительность удержания",
}


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def larynx_profiles(model, cfg):
    glottis = model.find('.//glottis_model[@selected="1"]')
    controls = glottis.findall("control_params/param")
    names = [c.attrib["abbr"] for c in controls]
    fixed = {c.attrib["abbr"]: float(c.attrib["default"]) for c in controls
             if c.attrib["abbr"] in cfg["fixed_glottal"]}
    shapes = {s.attrib["name"]: [float(p.attrib["value"]) for p in s.findall("control_param")]
              for s in glottis.findall("shapes/shape")}
    if any(len(shape) != len(names) for shape in shapes.values()):
        raise ValueError("Unexpected JD2 glottal preset structure")
    profiles = {key: dict(zip(names, shapes[preset], strict=True)) | fixed
                for key, preset in cfg["larynx"].items()}
    return names, fixed, profiles


def endpoint(label, entry, vtl, cfg, larynx):
    groups = cfg["move_order"]
    q = dict(zip(vtl.names, vtl.shape(entry["pose"]).tolist(), strict=True))
    if blend := entry.get("blend"):
        other = dict(zip(vtl.names, vtl.shape(blend["pose"]), strict=True))
        for key in blend["only"]:
            q[key] += float(blend["fraction"] * (other[key] - q[key]))
    q.update(cfg["fixed_tract"], VO=cfg["nasal_velum"] if entry.get("nasal") else cfg["oral_velum"])
    pose = {key: [q[coordinate] for coordinate in columns] for key, columns in groups.items()}
    return dict(id=label, pose=q, geometry=pose, glottis=larynx[entry["larynx"]],
                oral_timing={"program": entry["timing"], "release_pose": entry.get("release_pose")},
                hold=entry.get("length", "short"), preset=entry["pose"],
                proxy=entry.get("proxy", ""), larynx_profile=entry["larynx"])


def control_state(target):
    return target["geometry"] | {key: target[key] for key in ("glottis", "oral_timing", "hold")}


def traverse(before, after, order):
    state = before.copy()
    for move in order:
        state[move] = after[move]
        yield move, state.copy()
    if state != after:
        raise ValueError("Path does not reach the complete target")


def changes_text(before, after, active, groups):
    fields = []
    for name in active:
        if name in groups:
            edits = [f"{key} {a:.6g}→{b:.6g}" for key, a, b in zip(
                groups[name], before[name], after[name], strict=True) if a != b]
        elif name == "glottis":
            edits = [f"{key} {value:.6g}→{after[name][key]:.6g}" for key, value in before[name].items()
                     if value != after[name][key]]
        elif name == "oral_timing":
            edits = [f"{before[name]['program']}→{after[name]['program']}"]
            old_release, new_release = (s[name]["release_pose"] for s in (before, after))
            if old_release != new_release:
                edits.append(f"release_pose {old_release}→{new_release}")
        else:
            edits = [f"{before[name]}→{after[name]}"]
        fields.append(f"{name}: " + ", ".join(edits))
    return " | ".join(fields)


def geometry_summary(state, groups, fixed, vtl, cache):
    values = fixed | {coordinate: value for name, coords in groups.items()
                      for coordinate, value in zip(coords, state[name], strict=True)}
    q = tuple(values[key] for key in vtl.names)
    if q not in cache:
        tube = vtl.tube(q)
        area = np.asarray(tube["areas_cm2"])
        if not np.isfinite(area).all() or (area <= 0).any() or not math.isfinite(tube["velum_cm2"]):
            raise ValueError("VTL returned invalid tube geometry")
        i = int(area.argmin())
        geometry = np.r_[area, tube["lengths_cm"], tube["velum_cm2"], tube["incisor_cm"]]
        fingerprint = hashlib.sha256(np.round(geometry, 6).astype("<f8").tobytes()).hexdigest()
        cache[q] = dict(min_cm2=float(area[i]), lip_cm2=float(area[-1]), min_section=i,
                        min_articulator=tube["articulators"][i], velum_cm2=tube["velum_cm2"],
                        near_floor=bool(area[i] <= 0.00010001), tube_sha256_1e6=fingerprint)
    return cache[q]


def build(config, run):
    cfg = json.loads(config.read_bytes())
    inventory = ROOT / cfg["inventory"]
    speaker = ROOT / cfg["speaker"]
    labels = json.loads(inventory.read_bytes())["labels"]
    if set(cfg["targets"]) != set(labels):
        raise ValueError("The target recipes must cover the entire selected inventory")
    glottal_names, fixed, larynx = larynx_profiles(ET.parse(speaker).getroot(), cfg)
    vtl = VocalTractLab(speaker.parent, speaker.name)
    try:
        make_catalog(cfg, labels, larynx, fixed, glottal_names, vtl, run)
    finally:
        vtl.close()
    files = (config.resolve(), inventory, speaker, speaker.parent / "VocalTractLabApi.dll")
    save_json(run / "data.json", [
        dict(id=p.relative_to(ROOT).as_posix(), sha256=sha256(p)) for p in files
    ])
    save_json(run / "environment.json", environment())


def make_catalog(cfg, labels, larynx, fixed, glottal_names, vtl, run):
    groups = cfg["move_order"]
    fixed_tract = cfg["fixed_tract"]
    if sorted([*fixed_tract, *(k for g in groups.values() for k in g)]) != sorted(vtl.names):
        raise ValueError("Each tract coordinate must belong to one control or be fixed")
    if glottal_names != vtl.glottis_names:
        raise ValueError("Glottal coordinate names do not match the selected VTL model")
    targets = {label: endpoint(label, entry, vtl, cfg, larynx) for label, entry in cfg["targets"].items()}
    low, high = np.asarray(vtl.minimum), np.asarray(vtl.maximum)
    for label, target in targets.items():
        q = np.array(list(target["pose"].values()))
        if ((q < low) | (q > high)).any():
            raise ValueError(f"Target out of JD2 range: {label}")
        check = np.array([high[i] if key in {"TRX", "TRY"} else q[i] for i, key in enumerate(vtl.names)])
        if vtl.tube(q) != vtl.tube(check):
            raise ValueError(f"JD2 no longer ignores manual tongue-root inputs: {label}")
        pose = target["oral_timing"]["release_pose"]
        if pose is not None:
            target["release_geometry"] = dict(zip(vtl.names, vtl.shape(pose).tolist(), strict=True))
            target["release_geometry"].update(cfg["fixed_tract"], VO=target["pose"]["VO"])
        target["ipa"] = labels[label]["ipa"]
        target["type"] = labels[label]["features"]["type"]
    cache = {}
    rows, trace, detailed, example = [], [], [], []
    histogram = Counter()
    for a, b in permutations(targets, 2):
        first, last = targets[a], targets[b]
        before, after = control_state(first), control_state(last)
        active = [key for key in before if before[key] != after[key]]
        if not active:
            raise ValueError(f"Identical full target recipes: {a}, {b}")
        histogram[len(active)] += 1
        keep_trace = (a, b) == ("v", "z")
        record = dict(source_b1=a, target_b1=b, source_ipa=first["ipa"], target_ipa=last["ipa"],
                      source_type=first["type"], target_type=last["type"], steps=len(active),
                      source_proxy=first["proxy"], target_proxy=last["proxy"],
                      control_changes=changes_text(before, after, active, groups))
        trace.append(dict(source=a, target=b, route_a=active, route_b=active[::-1]))
        for route, order in (("a", active), ("b", active[::-1])):
            record[f"route_{route}"] = " → ".join(MOVES[key] for key in order)
            points = [("start", before), *traverse(before, after, order)]
            results = [geometry_summary(q, groups, fixed_tract, vtl, cache) for _, q in points]
            record[f"near_closure_intermediates_{route}"] = sum(p["near_floor"] for p in results[1:-1])
            record[f"tract_steps_without_tube_change_{route}"] = sum(
                move in groups and left["tube_sha256_1e6"] == right["tube_sha256_1e6"]
                for move, left, right in zip(order, results[:-1], results[1:], strict=True))
            if keep_trace:
                for i, ((move, state), tube) in enumerate(zip(points, results, strict=True)):
                    example.append(dict(path=route, step=i, move=move, **tube))
                    detailed.append(dict(path=route, step=i, move=move, controls=state, tube=tube))
        rows.append(record)
    for target in targets.values():
        target["tube"] = geometry_summary(control_state(target), groups, fixed_tract, vtl, cache)
    write_table(run / "tables/routes.csv", rows)
    write_table(run / "tables/v_to_z_geometry.csv", example)
    save_json(run / "results/targets.json", targets)
    save_json(run / "results/route_orders.json", trace)
    save_json(run / "results/v_to_z_controls.json", detailed)
    save_json(run / "results/coverage.json", dict(
        endpoints=len(targets), directed_pairs=len(rows), two_distinct_orders=sum(r["steps"] > 1 for r in rows),
        pair_types={f"{a}->{b}": sum(r["source_type"] == a and r["target_type"] == b for r in rows)
                    for a in ("consonant", "vowel") for b in ("consonant", "vowel")},
        step_histogram=dict(sorted(histogram.items())), tract_waypoints=len(cache),
        routes_with_floor_intermediate=sum(r[f"near_closure_intermediates_{key}"] > 0
                                           for r in rows for key in ("a", "b")),
        tract_steps_without_tube_change=sum(r[f"tract_steps_without_tube_change_{key}"]
                                           for r in rows for key in ("a", "b")),
        fixed_glottal=fixed, tract_coords=groups,
        fixed_tract_inputs=fixed_tract, automatic_tongue_root_targets_checked=len(targets),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    build(args.config, args.run)
