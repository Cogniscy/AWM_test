"""Streamlit editor for the CORPRES transition graph."""
import json
import math

import altair as alt
import pandas as pd
import streamlit as st

from transition_graph import edit, initial_graph, save_version, transition, two_step_paths, version_id


FEATURE_COLORS = {
    "backness": "#007b83",
    "height": "#aa4733",
    "manner": "#7754a3",
    "palatalized": "#c45c00",
    "place": "#2166ac",
    "voice": "#267638",
    "vowel_variant": "#ad3e77",
}


def network(labels, shown_labels, edges, chain=()):
    coords = {label: (math.cos(angle), math.sin(angle))
              for i, label in enumerate(labels)
              for angle in [2 * math.pi * i / len(labels)]}
    chain_edges = {(edge["source"], edge["target"]) for edge in chain}
    chain_labels = {label for pair in chain_edges for label in pair}
    nodes = pd.DataFrame(
        [{"label": label, "x": coords[label][0], "y": coords[label][1],
          "in_chain": label in chain_labels} for label in shown_labels],
        columns=["label", "x", "y", "in_chain"],
    )
    source_pick = alt.selection_point(
        name="source_node", fields=["label"], on="click[!event.shiftKey]", toggle=False, empty=False,
    )
    target_pick = alt.selection_point(
        name="target_node", fields=["label"], on="click[event.shiftKey]", toggle=False, empty=False,
    )
    axis = {"axis": None, "scale": alt.Scale(domain=[-1.16, 1.16])}
    base = alt.Chart(nodes).encode(x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis))
    points = base.mark_circle(size=450, opacity=1).encode(
        color=alt.condition(source_pick, alt.value("#172b4d"), alt.value("#46657d")),
        stroke=alt.condition("datum.in_chain", alt.value("#e9a52b"), alt.value("white")),
        strokeWidth=alt.condition("datum.in_chain", alt.value(3), alt.value(1)),
        tooltip=[alt.Tooltip("label:N", title="Метка")],
    )
    target_ring = points.mark_circle(size=650, filled=False, stroke="#118c83", strokeWidth=3).encode(
        color=alt.value("#118c83"), stroke=alt.value("#118c83"), strokeWidth=alt.value(3),
        opacity=alt.condition(target_pick, alt.value(1), alt.value(0)),
    )
    captions = base.mark_text(color="white", fontSize=10).encode(text="label:N")
    hit_area = base.mark_circle(size=450, opacity=0).encode(
        tooltip=[alt.Tooltip("label:N", title="Метка")],
    ).add_params(source_pick, target_pick)

    if not edges:
        return (target_ring + points + captions + hit_area).properties(height=580)
    lines = []
    ordered_edges = sorted(edges, key=lambda edge: (edge["source"], edge["target"]) in chain_edges)
    for edge in ordered_edges:
        x, y = coords[edge["source"]]
        end_x, end_y = coords[edge["target"]]
        dx, dy = end_x - x, end_y - y
        length = math.hypot(dx, dy)
        offset_x, offset_y = -.014 * dy / length, .014 * dx / length
        x, y = x + offset_x, y + offset_y
        end_x, end_y = end_x + offset_x, end_y + offset_y
        lines.append({**edge, "in_chain": (edge["source"], edge["target"]) in chain_edges,
                      "x": x, "y": y, "end_x": end_x, "end_y": end_y,
                      "arrow_x": end_x - .06 * dx / length,
                      "arrow_y": end_y - .06 * dy / length,
                      "angle": math.degrees(math.atan2(dx, dy)) % 360})
    line = alt.Chart(pd.DataFrame(lines).astype({"from": str, "to": str}))
    features = sorted({edge["feature"] for edge in edges})
    color = alt.Color("feature:N", title="Признак", scale=alt.Scale(
        domain=features, range=[FEATURE_COLORS.get(feature, "#666666") for feature in features],
    ), legend=alt.Legend(orient="bottom"))
    line_opacity = alt.condition("datum.in_chain", alt.value(1), alt.value(.13 if chain else .5))
    arrow_opacity = alt.condition("datum.in_chain", alt.value(1), alt.value(.22 if chain else .85))
    tooltip = ["source:N", "target:N", "feature:N", "from:N", "to:N"]
    rules = line.mark_rule().encode(
        x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), x2="end_x:Q", y2="end_y:Q", color=color, tooltip=tooltip,
        opacity=line_opacity,
        strokeWidth=alt.condition("datum.in_chain", alt.value(4), alt.value(1.5)),
    )
    arrows = line.mark_point(shape="triangle-up", filled=True, size=42).encode(
        x=alt.X("arrow_x:Q", **axis), y=alt.Y("arrow_y:Q", **axis), angle=alt.Angle("angle:Q", scale=None),
        color=color, opacity=arrow_opacity, tooltip=tooltip,
    )
    return (rules + arrows + target_ring + points + captions + hit_area).properties(height=580)


def render(root):
    st.title("Граф переходов")
    directory = root / "configs/transition_graphs"
    versions = {p.stem: p for p in sorted(directory.glob("*.json"))}
    base = st.selectbox("Версия графа", ["pilot", *versions],
                        format_func=lambda v: "Исходный пилот" if v == "pilot" else v[:16])
    try:
        if st.session_state.get("transition_base") != base:
            graph = initial_graph(root / "configs") if base == "pilot" else json.loads(versions[base].read_text())
            if base != "pilot" and version_id(graph) != base:
                raise ValueError("Файл сохранённой версии изменён.")
            st.session_state.transition_draft = graph
            st.session_state.transition_base = base
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Не удалось открыть граф: {error}")
        return

    graph = st.session_state.transition_draft
    labels = sorted(graph["labels"])
    enabled = [edge for edge in graph["edges"] if edge["enabled"]]
    st.caption(f"{len(labels)} метка · {len(enabled)} включённых переходов · "
               f"{len(graph['edges']) - len(enabled)} отключено")
    view, routes = st.tabs(["Схема", "Двухшаговые пути"])
    with view:
        focus = st.selectbox("Фильтр по метке", [None, *labels], format_func=lambda v: v or "Все")
        features = st.multiselect("Фильтр по признаку", sorted({e["feature"] for e in enabled}))
        matching = [e for e in enabled if not features or e["feature"] in features]
        shown = [e for e in matching if focus is None or focus in (e["source"], e["target"])]
        shown_labels = labels if focus is None and not features else sorted(
            {label for edge in shown for label in (edge["source"], edge["target"])} | ({focus} if focus else set()))
        chains = {
            " → ".join((first["source"], first["target"], second["target"])): (first, second)
            for paths in two_step_paths(shown).values()
            for first, second in paths
        }
        chain = st.selectbox(
            "Выделить двухшаговую цепочку", ["Без выделения", *sorted(chains)],
            disabled=not chains,
        )
        if not shown:
            st.info("Нет включённых переходов для выбранных фильтров.")
        st.caption(f"На графе · {len(shown_labels)} фонем · {len(shown)} переходов")
        st.caption("Нажми на исходную фонему, затем Shift + клик по целевой. Можно выбрать пару и под схемой.")
        selected = st.altair_chart(
            network(labels, shown_labels, shown, chains.get(chain, ())),
            width="stretch", on_select="rerun", selection_mode=["source_node", "target_node"],
            key=f"transition_network_{base}",
        )
        source_nodes = selected.selection.get("source_node", [])
        target_nodes = selected.selection.get("target_node", [])
        picked_source = source_nodes[0]["label"] if source_nodes else None
        picked_target = target_nodes[0]["label"] if target_nodes else None
        source_col, target_col = st.columns(2)
        source = source_col.selectbox("Из", labels, index=labels.index(picked_source or "b")
                                     if (picked_source or "b") in labels else 0,
                                     key=f"transition_source_{base}_{picked_source}")
        target = target_col.selectbox("В", labels, index=labels.index(picked_target or "p")
                                     if (picked_target or "p") in labels else 0,
                                     key=f"transition_target_{base}_{picked_target}")
        active = {(e["source"], e["target"]) for e in enabled}
        forward = "включён" if (source, target) in active else "отключён или отсутствует"
        backward = "включён" if (target, source) in active else "отключён или отсутствует"
        st.caption(f"{source} → {target} · {forward} | {target} → {source} · {backward}")
        try:
            pair = transition(graph["labels"], source, target)
        except ValueError as error:
            st.caption(str(error))
        else:
            st.caption(f"{pair['feature']} · {pair['from']} → {pair['to']}")
            has_forward = (source, target) in active
            has_backward = (target, source) in active
            actions = [
                ("Добавить стрелку", "enable", has_forward),
                ("Убрать стрелку", "disable", not has_forward),
                ("Развернуть", "reverse", not has_forward),
                ("Оба направления", "both", has_forward and has_backward),
            ]
            for col, (title, action, disabled) in zip(st.columns(4), actions):
                if col.button(title, disabled=disabled):
                    st.session_state.transition_draft = edit(graph, source, target, action)
                    st.rerun()
        with st.expander("Сведения о фонеме"):
            label = source
            info = graph["labels"][label]
            st.write(f"**{label} · {info['ipa']}**")
            st.write(info["features"])
            st.dataframe([info["counts"]], hide_index=True)
            st.dataframe([{**e, "from": str(e["from"]), "to": str(e["to"])}
                          for e in enabled if label in (e["source"], e["target"])], hide_index=True)
    with routes:
        paths = two_step_paths(enabled)
        multiple = st.checkbox("Только пары с несколькими порядками признаков")
        candidates = sorted(key for key, values in paths.items()
                            if not multiple or len({tuple(edge["feature"] for edge in path)
                                                    for path in values}) > 1)
        st.caption(f"Доступно пар с двухшаговым маршрутом: {len(candidates)}")
        if candidates:
            starts = sorted({a for a, _ in candidates})
            begin = st.selectbox("Начало маршрута", starts, index=starts.index("b") if "b" in starts else 0)
            ends = [b for a, b in candidates if a == begin]
            end = st.selectbox("Цель маршрута", ends, index=ends.index("p'") if "p'" in ends else 0)
            st.dataframe([{"Маршрут": f"{begin} → {a['target']} → {end}",
                           "Первый шаг": a["feature"], "Второй шаг": b["feature"]}
                          for a, b in paths[begin, end]], hide_index=True)
    st.caption(f"Идентификатор текущего графа · {version_id(graph)}")
    if st.button("Сохранить версию графа", type="primary"):
        try:
            saved = save_version(directory, graph)
            st.success(f"Версия сохранена: {saved.relative_to(root)}")
        except (OSError, ValueError) as error:
            st.error(f"Не удалось сохранить версию: {error}")
