"""Streamlit editor for the CORPRES transition graph."""
import json
from functools import lru_cache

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


@lru_cache(maxsize=1)
def graph_editor(assets):
    return st.components.v2.component(
        "phoneme_graph_editor",
        html='<div class="graph-editor-root"></div>',
        js=(assets / "editor.js").read_text(),
        css="/* Bundled editor styles */\n" + (assets / "editor.css").read_text(),
    )


def allowed_pairs(labels):
    allowed = {}
    for source in labels:
        targets = {}
        for target in labels:
            try:
                pair = transition(labels, source, target)
            except ValueError:
                continue
            targets[target] = {**pair, "from": str(pair["from"]), "to": str(pair["to"])}
        allowed[source] = targets
    return allowed


def load_editor(root):
    try:
        return graph_editor(root / "graph_editor/dist")
    except FileNotFoundError:
        st.error("Сначала собери редактор графа по инструкции в README.")
        return None


def render_editor(root, base, graph, enabled, shown, chain):
    editor = load_editor(root)
    if editor is None:
        return

    key = "phoneme_graph_editor"

    def apply_edit():
        event = st.session_state[key].get("edit")
        if not event:
            return
        try:
            source, target, action = (event[field] for field in ("source", "target", "action"))
            if action not in ("enable", "disable", "reverse", "both"):
                raise ValueError("Неизвестное действие.")
            current = st.session_state.transition_draft
            transition(current["labels"], source, target)
            st.session_state.transition_draft = edit(current, source, target, action)
        except (KeyError, TypeError, ValueError) as error:
            st.session_state.transition_edit_error = str(error)

    if error := st.session_state.pop("transition_edit_error", None):
        st.error(f"Не удалось изменить переход. {error}")

    labels = dict(sorted(graph["labels"].items()))
    editor(
        key=key,
        data={
            "base": base,
            "labels": labels,
            "edges": enabled,
            "shown": shown,
            "allowed": allowed_pairs(labels),
            "chain": [[edge["source"], edge["target"]] for edge in chain],
            "colors": FEATURE_COLORS,
        },
        on_edit_change=apply_edit,
    )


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
        st.caption(f"На графе · {len(labels)} фонем · {len(shown)} переходов")
        render_editor(root, base, graph, enabled, shown, chains.get(chain, ()))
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
            pair_paths = paths[begin, end]
            if diagram := load_editor(root):
                diagram(
                    key="phoneme_route_diagram",
                    data={
                        "mode": "routes",
                        "start": begin,
                        "end": end,
                        "paths": pair_paths,
                        "colors": FEATURE_COLORS,
                    },
                )
            st.dataframe([{"Маршрут": f"{begin} → {a['target']} → {end}",
                           "Первый шаг": a["feature"], "Второй шаг": b["feature"]}
                          for a, b in pair_paths], hide_index=True)
    st.caption(f"Идентификатор текущего графа · {version_id(graph)}")
    if st.button("Сохранить версию графа", type="primary"):
        try:
            saved = save_version(directory, graph)
            st.success(f"Версия сохранена: {saved.relative_to(root)}")
        except (OSError, ValueError) as error:
            st.error(f"Не удалось сохранить версию: {error}")
