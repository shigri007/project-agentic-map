from __future__ import annotations

from .benchmark import *

def build_agent_layers(pdk: Any, ans: "AgentAnswer") -> List[Any]:


    layers: List[Any] = []
    ma = ans.map_actions or {}

    if ma.get("polygon"):
        layers.append(pdk.Layer(
            "PolygonLayer", [{"polygon": ma["polygon"], "tt": "<b>Query area</b>"}],
            id="agent_area", get_polygon="polygon",
            get_fill_color=[255, 220, 0, 45], get_line_color=[255, 200, 0, 240],
            line_width_min_pixels=2, stroked=True, filled=True, pickable=False))

    if ma.get("density_cells"):
        cells = [{"polygon": c["polygon"],
                  "color": [255, int(max(0, 200 - c["density_per_ha"] * 9)), 40, 150],
                  "tt": f"<b>Density cell</b><br/>{c['count']} buildings"
                        f"<br/>{c['density_per_ha']} per ha"}
                 for c in ma["density_cells"]]
        layers.append(pdk.Layer("PolygonLayer", cells, id="agent_density",
                                get_polygon="polygon", get_fill_color="color",
                                stroked=True, get_line_color=[255, 255, 255, 120],
                                line_width_min_pixels=1, pickable=True))

    polys, paths, pts = [], [], []
    for e in ans.entities[:4000]:
        if not isinstance(e, dict):
            continue
        tt = (f"<b>RESULT — {_esc(e.get('name') or e.get('feature_type') or e.get('id'))}</b><br/>"
              f"id: {_esc(e.get('id'))}"
              + (f"<br/>distance: {e['_distance_m']:.0f} m" if e.get("_distance_m") is not None else "")
              + (f"<br/>height: {e['height_m']} m ({_esc(e.get('height_source'))})"
                 if e.get("height_m") is not None else ""))
        if e.get("polygon"):
            polys.append({"polygon": e["polygon"], "elevation": e.get("height_m", 4) or 4, "tt": tt})
        elif e.get("path"):
            paths.append({"path": e["path"], "tt": tt})
        elif e.get("centroid"):
            pts.append({"position": e["centroid"], "tt": tt})
    if polys:
        layers.append(pdk.Layer("PolygonLayer", polys, id="agent_result_poly",
                                get_polygon="polygon", get_elevation="elevation",
                                extruded=True, get_fill_color=[255, 0, 190, 235],
                                pickable=True, auto_highlight=True))
    if paths:
        layers.append(pdk.Layer("PathLayer", paths, id="agent_result_path",
                                get_path="path", get_color=[255, 0, 190, 245],
                                get_width=9, width_min_pixels=3, pickable=True))
    if pts:
        layers.append(pdk.Layer("ScatterplotLayer", pts, id="agent_result_pts",
                                get_position="position", get_fill_color=[255, 0, 190, 245],
                                get_radius=45, radius_min_pixels=7, radius_max_pixels=26,
                                stroked=True, get_line_color=[255, 255, 255, 240],
                                line_width_min_pixels=2, pickable=True))

    rt = ma.get("route")
    if rt and rt.get("path"):
        layers.append(pdk.Layer(
            "PathLayer", [{"path": rt["path"],
                           "tt": f"<b>Route</b><br/>{rt['total_length_m']/1000:.2f} km"
                                 f"<br/>~{rt['estimated_minutes']:.0f} min ({rt['mode']})"}],
            id="agent_route", get_path="path", get_color=[0, 120, 255, 250],
            get_width=12, width_min_pixels=4, rounded=True, pickable=True))
        ends = [{"position": rt["path"][0], "tt": "<b>Route origin</b>"},
                {"position": rt["path"][-1], "tt": "<b>Route destination</b>"}]
        layers.append(pdk.Layer("ScatterplotLayer", ends, id="agent_route_ends",
                                get_position="position", get_fill_color=[0, 120, 255, 250],
                                get_radius=60, radius_min_pixels=8, stroked=True,
                                get_line_color=[255, 255, 255, 255],
                                line_width_min_pixels=2, pickable=True))

    mk = ma.get("marker")
    if mk:
        layers.append(pdk.Layer(
            "ScatterplotLayer", [{"position": [mk["lon"], mk["lat"]],
                                  "tt": f"<b>{_esc(mk.get('label'))}</b>"}],
            id="agent_marker", get_position="position", get_fill_color=[255, 210, 0, 250],
            get_radius=70, radius_min_pixels=9, stroked=True,
            get_line_color=[40, 40, 40, 255], line_width_min_pixels=2, pickable=True))
    return layers


def answer_view(ans: "AgentAnswer", lat: float, lon: float, zoom: float
                ) -> Tuple[float, float, float]:


    pts: List[Tuple[float, float]] = []
    ma = ans.map_actions or {}
    if (ma.get("route") or {}).get("path"):
        pts += [(p[1], p[0]) for p in ma["route"]["path"]]
    for e in ans.entities[:2000]:
        if isinstance(e, dict) and e.get("centroid"):
            pts.append((e["centroid"][1], e["centroid"][0]))
    if ma.get("marker"):
        pts.append((ma["marker"]["lat"], ma["marker"]["lon"]))
    if not pts:
        return (lat, lon, zoom)
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    span = max(max(lats) - min(lats), (max(lons) - min(lons)) * 0.83, 1e-4)


    return (sum(lats) / len(lats), sum(lons) / len(lons),
            max(11.0, min(16.0, math.log2(180.0 / span) - 1.2)))


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def render_app() -> None:
    import streamlit as st
    import pydeck as pdk

    st.set_page_config(page_title=f"{APP_NAME} -- Islamabad Digital Twin",
                       page_icon="🛰️", layout="wide")

    cfg = load_config()
    setup_logging(HERE / cfg.log_dir)

    st.markdown(
        f"### 🛰️ {APP_NAME} — Islamabad 3D Digital Twin "
        f"<span style='font-size:0.55em;opacity:0.7'>Stage {STAGE} · v{VERSION}</span>",
        unsafe_allow_html=True)

    @st.cache_data(show_spinner="Loading semantic entity store…")
    def _load(region: str, mtime: float):
        return load_entities(cfg)

    ent_path = cfg.paths(HERE)["entities"]
    if not ent_path.exists():
        st.error(
            f"No entity store found at `{ent_path}`.\n\n"
            "Build it first (this caches OSM locally so the app never re-queries "
            "OSM on launch):\n\n"
            "```bash\npython -m geotwin_agent download\npython -m geotwin_agent build\n```\n\n"
            "No network? Use the clearly-labelled offline fixture instead:\n\n"
            "```bash\npython -m geotwin_agent download --synthetic\npython -m geotwin_agent build\n```"
        )
        st.stop()

    store = _load(cfg.active_region, ent_path.stat().st_mtime)
    if not store:
        st.error("Entity store is unreadable — re-run `python -m geotwin_agent build`.")
        st.stop()

    if store.get("meta", {}).get("synthetic"):
        st.error(
            "⚠️ **SYNTHETIC DEMO DATA** — this map shows randomly generated test "
            "geometry, **not** real Islamabad. It exists only so the pipeline can "
            "run offline. Run `python -m geotwin_agent download --force` with "
            "network access for real OpenStreetMap data.", icon="⚠️")

    qr = quality_report(store)


    @st.cache_resource(show_spinner="Indexing the semantic city model…")
    def _agent(region: str, mtime: float):
        es = EntityStore(store, cfg)
        return GeoTwinAgent(es, cfg, florence=make_florence(cfg), root=HERE)

    agent = _agent(cfg.active_region, ent_path.stat().st_mtime)


    sb = st.sidebar
    sb.header("🤖 Ask GeoTwin-Agent")
    samples = [
        "—",
        "Find hospitals within 2 km of F-8 Markaz.",
        "Show buildings taller than 20 m within 500 m of F-7 Markaz.",
        "What is the nearest hospital to F-8 Markaz?",
        "Find schools within 500 m of parks.",
        "Which roads have trees but no nearby pedestrian crossings?",
        "Find the shortest walking route from F-8 Markaz to F-7 Markaz.",
        "Find a walking route from F-7 Markaz to Blue Area avoiding major roads.",
        "Find tall buildings taller than 20 m near parks but more than 300 m from major roads.",
        "Show areas containing high building density.",
        "Describe what is present around this selected location.",
        "Are trees visible near this mapped road?",
        "Which roads around this hospital are in relatively low-lying terrain?",
        "Why did you select this result?",
    ]
    pick = sb.selectbox("Example questions", samples, index=0)


    st.session_state.setdefault("query_box", "")
    if pick != "—" and st.session_state.get("_last_pick") != pick:
        st.session_state["_last_pick"] = pick
        st.session_state["query_box"] = pick
    query = sb.text_area("Question", key="query_box", height=80,
                         placeholder="e.g. Show buildings taller than 20 m near this hospital")
    sb.caption("Tip: press Ctrl+Enter in the box to submit without clicking.")
    c_ask, c_clear = sb.columns(2)
    if c_ask.button("Ask", type="primary", use_container_width=True) and query.strip():
        sel = None
        sid = st.session_state.get("sel_id")
        if sid:
            e = agent.es.get(sid)
            if e:
                sel = {"lat": e["centroid"][1], "lon": e["centroid"][0],
                       "label": e.get("name") or e["id"], "entity_id": e["id"]}
        with st.spinner("Planning and executing spatial operations…"):
            st.session_state["answer"] = agent.ask(query, selection=sel)
        st.session_state["zoom_to_answer"] = True
    if c_clear.button("Clear", use_container_width=True):
        st.session_state.pop("answer", None)
        st.session_state.pop("sel_id", None)
        st.session_state["query_box"] = ""
        st.session_state.pop("_last_pick", None)
        st.rerun()
    show_trace = sb.checkbox("Show reasoning trace", value=True,
                             help="Task-level plan, tool arguments and verification "
                                  "checks — not hidden model chain-of-thought.")

    answer: Optional[AgentAnswer] = st.session_state.get("answer")
    sb.header("🗺️ Layers")
    show = set()
    for key, label, default in [
        ("buildings", "Buildings (3D)", True), ("roads", "Roads", True),
        ("hospitals", "Hospitals / clinics", True), ("schools", "Schools", True),
        ("parks", "Parks", True), ("vegetation", "Vegetation", False),
        ("water", "Water", True), ("pois", "Other POIs", False),
    ]:
        n = (qr["counts"].get(key)
             or sum(1 for r in store.get("pois", [])
                    if r["category"] == {"hospitals": "healthcare", "schools": "education",
                                         "pois": "poi"}.get(key, "")))
        if sb.checkbox(f"{label}  ({n})", value=default, key=f"lay_{key}"):
            show.add(key)

    sb.header("🏢 Buildings")
    hmax_data = max([r["height_m"] for r in store.get("buildings", [])] or [60.0])
    h_lo, h_hi = sb.slider("Height range (m)", 0.0, float(math.ceil(hmax_data)),
                           (0.0, float(math.ceil(hmax_data))), step=1.0)
    colour_mode = sb.radio(
        "Colour buildings by",
        ["height", "provenance", "use"], index=0, horizontal=True,
        help="`provenance` colours by height_source: green = OSM-observed, "
             "amber = inferred from levels, grey = default estimate. Use it to "
             "see which heights are measured and which are estimated.")
    elev_scale = sb.slider("Vertical exaggeration", 0.5, 4.0, 1.0, 0.1)

    sb.header("🛣️ Roads")
    road_classes = set(sb.multiselect("Road classes", ["major", "minor", "pedestrian", "other"],
                                      default=["major", "minor", "pedestrian"]))

    sb.header("🎥 Camera")
    place = sb.selectbox("Fly to", ["(region centre)"] + list(cfg.gazetteer))
    pitch = sb.slider("Pitch", 0.0, 75.0, cfg.default_pitch, 1.0)
    bearing = sb.slider("Bearing", -180.0, 180.0, cfg.default_bearing, 5.0)
    zoom = sb.slider("Zoom", 10.0, 18.0, cfg.default_zoom, 0.25)
    style_name = sb.selectbox("Basemap", list(CARTO_STYLES), index=0)

    if place != "(region centre)":
        lat, lon = cfg.gazetteer[place]
        if not in_bbox(lat, lon, cfg.bbox):
            sb.warning(f"“{place}” lies outside the active region bbox — "
                       f"switch `active_region` to `islamabad_extended` in config.yaml.")
    else:
        lat, lon = cfg.center


    if answer is not None and st.session_state.pop("zoom_to_answer", False):
        lat, lon, zoom = answer_view(answer, lat, lon, zoom)
        st.session_state["cam"] = (lat, lon, zoom)
    elif st.session_state.get("cam") and place == "(region centre)":
        lat, lon, zoom = st.session_state["cam"]

    perf = sb.expander("⚡ Performance", expanded=False)
    cull = perf.checkbox("Draw only what is in view", value=True,
                         help="The whole deck is re-serialised and re-sent on every "
                              "interaction. Culling to the viewport is the single "
                              "biggest speed-up on a remote/tunnelled session.")
    budget = perf.slider("Max buildings drawn", 500, int(cfg.max_buildings_render),
                         min(4000, int(cfg.max_buildings_render)), 500)
    focus = perf.checkbox("Hide base buildings while a result is shown", value=False,
                          help="Fastest mode: draws only the agent's result geometry.")

    show_eff = set(show)
    if focus and answer is not None and answer.entities:
        show_eff.discard("buildings")

    cull_center = (lat, lon) if cull else None
    cull_radius = viewport_radius_m(zoom) if cull else None


    pkey = (h_lo, h_hi, colour_mode, tuple(sorted(show_eff)), tuple(sorted(road_classes)),
            budget, cull, round(lat, 4), round(lon, 4), round(zoom, 2),
            st.session_state.get("sel_id"))
    pcache = st.session_state.setdefault("_payload_cache", {})
    if pcache.get("key") != pkey:
        t_pay = time.time()
        pcache["key"] = pkey
        pcache["payload"] = build_render_payload(
            store, cfg, height_filter=(h_lo, h_hi), colour_mode=colour_mode,
            show=show_eff, road_classes=road_classes,
            selected_id=st.session_state.get("sel_id"),
            center=cull_center, radius_m=cull_radius, budget=budget)
        pcache["ms"] = (time.time() - t_pay) * 1000.0
    payload = pcache["payload"]
    n_drawn = sum(len(v) for v in payload.values())
    perf.caption(f"{n_drawn:,} features in the current frame · "
                 f"built in {pcache.get('ms', 0):.0f} ms"
                 + (f" · viewport radius {cull_radius/1000:.1f} km" if cull_radius else ""))
    if n_drawn > 12000:
        perf.warning("That is a lot of geometry to send to the browser. Lower the "
                     "building budget or zoom in if the map feels slow.")


    layers = []
    if payload["water"]:
        layers.append(pdk.Layer("PolygonLayer", payload["water"], id="water",
                                get_polygon="polygon", get_fill_color="color",
                                stroked=False, filled=True, pickable=True))
    if payload["water_lines"]:
        layers.append(pdk.Layer("PathLayer", payload["water_lines"], id="water_lines",
                                get_path="path", get_color="color", get_width="width",
                                width_min_pixels=1, pickable=True))
    if payload["vegetation"]:
        layers.append(pdk.Layer("PolygonLayer", payload["vegetation"], id="vegetation",
                                get_polygon="polygon", get_fill_color="color",
                                stroked=False, filled=True, pickable=True))
    if payload["parks"]:
        layers.append(pdk.Layer("PolygonLayer", payload["parks"], id="parks",
                                get_polygon="polygon", get_fill_color="color",
                                stroked=False, filled=True, pickable=True))
    if payload["roads"]:
        layers.append(pdk.Layer("PathLayer", payload["roads"], id="roads",
                                get_path="path", get_color="color", get_width="width",
                                width_min_pixels=1, rounded=True, pickable=True))
    if payload["buildings"]:

        layers.append(pdk.Layer("PolygonLayer", payload["buildings"], id="buildings",
                                get_polygon="polygon", get_elevation="elevation",
                                get_fill_color="color", extruded=True, wireframe=False,
                                elevation_scale=elev_scale, pickable=True,
                                auto_highlight=True,
                                material={"ambient": 0.55, "diffuse": 0.7,
                                          "shininess": 24, "lightColor": [255, 255, 255]}))
    if payload["pois"]:
        layers.append(pdk.Layer("ScatterplotLayer", payload["pois"], id="pois",
                                get_position="position", get_fill_color="color",
                                get_radius="radius", radius_min_pixels=4,
                                radius_max_pixels=22, pickable=True, stroked=True,
                                get_line_color=[255, 255, 255, 220], line_width_min_pixels=1))

    view = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=pitch, bearing=bearing)
    if answer is not None:

        layers.extend(build_agent_layers(pdk, answer))
    deck = pdk.Deck(layers=layers, initial_view_state=view,
                    map_style=CARTO_STYLES[style_name],
                    tooltip={"html": "{tt}",
                             "style": {"backgroundColor": "rgba(20,22,28,0.92)",
                                       "color": "white", "fontSize": "12px",
                                       "maxWidth": "340px"}})


    try:
        _orig_to_json = deck.to_json

        def _compact_to_json() -> str:
            s = _orig_to_json()
            try:
                return json.dumps(json.loads(s), separators=(",", ":"))
            except Exception:
                return s

        deck.to_json = _compact_to_json
    except Exception as e:
        LOG.debug("compact deck serialisation unavailable: %s", e)

    col_map, col_side = st.columns([3, 1.25], gap="medium")

    with col_map:
        event = None
        try:
            event = st.pydeck_chart(deck, use_container_width=True, height=680,
                                    on_select="rerun", selection_mode="single-object")
        except TypeError:
            st.pydeck_chart(deck, use_container_width=True, height=680)
            st.caption("Click-to-select needs Streamlit ≥ 1.39 — hover tooltips still work. "
                       "Upgrade with `pip install -U streamlit`.")
        st.caption("Drag = pan · Ctrl/⌘+drag (or right-drag) = rotate & tilt · "
                   "scroll = zoom · hover = inspect · click = select object")


    try:
        picked = extract_selected_id(event)
    except Exception as e:
        picked = None
        LOG.debug("selection parse failed: %s", e)
    if picked:
        st.session_state["sel_id"] = picked[1]

    def _lookup(entity_id: str) -> Optional[Dict[str, Any]]:
        for key in ("buildings", "roads", "pois", "parks", "water", "vegetation"):
            for r in store.get(key, []):
                if r["id"] == entity_id:
                    return r
        return None

    with col_side:
        tabs = st.tabs(["🤖 Answer", "🔍 Object", "📊 Data", "🧾 Provenance", "🧭 Stage"])

        with tabs[0]:
            if answer is None:
                st.info("Ask a question in the sidebar. The agent translates it into "
                        "a plan of predefined spatial tools, executes them over the "
                        "cached city model, verifies the results, and highlights them "
                        "on the map.")
                st.caption("Nothing here is produced by a language model guessing "
                           "geography — every number comes from an executed tool.")
            else:
                a = answer
                st.markdown(f"**QUERY**  \n{a.query}")
                if a.uncertain:
                    st.warning("This answer is flagged **uncertain** — read the "
                               "limitation stated below.", icon="⚠️")
                st.markdown("**RESULT**")
                st.markdown(a.answer)
                st.caption(f"intent `{a.intent}` · confidence {a.intent_confidence:.2f} · "
                           f"{len(a.entities)} entities · {a.elapsed_ms:.0f} ms")

                if show_trace:
                    with st.expander("PLAN — operations executed", expanded=True):
                        for i, s in enumerate(a.steps, 1):
                            n = (s.result or {}).get("n")
                            mark = "✅" if s.ok else "❌"
                            st.markdown(f"{mark} **{i}. `{s.tool}`** — {s.why}"
                                        + (f"  → **{n}** result(s)" if n is not None else "")
                                        + (f"  \n&nbsp;&nbsp;`{s.error}`" if s.error else ""))
                            if s.args:
                                st.caption("args: " + json.dumps(
                                    {k: v for k, v in s.args.items() if k != "polygon"},
                                    ensure_ascii=False)[:300])
                    with st.expander("VERIFICATION"):
                        for c in a.verification["checks"]:
                            st.markdown(f"{'✅' if c['passed'] else '❌'} {c['check']}"
                                        + (f" (n={c['n_checked']})" if "n_checked" in c else ""))
                        if a.verification["violations"]:
                            st.warning(f"{len(a.verification['violations'])} result(s) "
                                       "were removed for failing a constraint.")

                if a.evidence:
                    with st.expander(f"EVIDENCE — top {min(12, len(a.evidence))}", expanded=False):
                        st.dataframe(a.evidence, use_container_width=True, hide_index=True)

                st.markdown("**DATA SOURCES**")
                for s_ in a.sources or ["(none — nothing was retrieved)"]:
                    st.markdown(f"- {s_}")
                st.caption("Map-derived and Florence-2-derived statements are labelled "
                           "separately in the answer text above.")

                if a.entities:
                    ids = [e.get("id") for e in a.entities[:200] if e.get("id")]
                    if ids:
                        sel_from_ans = st.selectbox("Inspect a result entity",
                                                    ["—"] + ids, key="ans_pick")
                        if sel_from_ans != "—":
                            st.session_state["sel_id"] = sel_from_ans
                st.download_button(
                    "Download reasoning trace (JSON)",
                    json.dumps(a.to_dict(), indent=2, ensure_ascii=False),
                    file_name="geotwin_trace.json", mime="application/json",
                    use_container_width=True)

        with tabs[1]:
            sel_id = st.session_state.get("sel_id")
            if not sel_id:
                st.info("Click a building, road or POI on the map to inspect its "
                        "full attribute record.")
            else:
                rec = _lookup(sel_id)
                if rec is None:
                    st.warning(f"`{sel_id}` is not in the entity store.")
                else:
                    st.markdown(f"**{rec.get('name') or rec.get('feature_type')}**")
                    rows = {
                        "id": rec["id"],
                        "feature_type": rec.get("feature_type"),
                        "OSM": f"{rec['provenance']['osm_type']}/{rec['provenance']['osm_id']}",
                        "lat, lon": f"{rec['centroid'][1]:.6f}, {rec['centroid'][0]:.6f}",
                    }
                    if rec["feature_type"] == "building":
                        rows.update({
                            "building_type": rec["building_type"],
                            "height_m": rec["height_m"],
                            "height_source": rec["height_source"],
                            "height_confidence": rec["height_confidence"],
                            "levels": rec.get("levels"),
                            "footprint_area_m2": rec.get("footprint_area_m2"),
                        })
                        if rec["height_source"] != "observed_osm":
                            st.warning(
                                "This height is **not an observed measurement**. "
                                f"It is `{rec['height_source']}` "
                                f"(confidence {rec['height_confidence']}).", icon="⚠️")
                    if rec["feature_type"] == "road":
                        rows.update({
                            "road_type": rec["road_type"], "road_class": rec["road_class"],
                            "length_m": rec["length_m"],
                            "pedestrian_access": rec["pedestrian_access"],
                            "vehicle_access": rec["vehicle_access"],
                        })
                    if rec["feature_type"] in ("poi", "park", "water", "vegetation"):
                        rows.update({"subcategory": rec.get("subcategory"),
                                     "area_m2": rec.get("area_m2")})
                    st.dataframe(
                        [{"field": k, "value": "—" if v is None else str(v)} for k, v in rows.items()],
                        use_container_width=True, hide_index=True)
                    with st.expander("Raw OSM tags"):
                        st.json(rec.get("tags", {}))
                    if st.button("Clear selection"):
                        st.session_state.pop("sel_id", None)
                        st.rerun()

        with tabs[2]:
            st.markdown(f"**Region:** {store['meta'].get('region_label')}")
            st.caption(f"bbox (S,W,N,E): `{store['meta']['bbox']}`")
            c1, c2 = st.columns(2)
            c1.metric("Buildings", f"{qr['counts'].get('buildings', 0):,}")
            c2.metric("Roads", f"{qr['counts'].get('roads', 0):,}")
            c1.metric("Road network", f"{qr['road_network_km']:,.0f} km")
            c2.metric("Footprint", f"{qr['total_footprint_km2']:.2f} km²")
            c1.metric("POIs", f"{qr['counts'].get('pois', 0):,}")
            c2.metric("Parks", f"{qr['counts'].get('parks', 0):,}")
            st.markdown("**Rendered now** (after filters)")
            st.write({k: len(v) for k, v in payload.items() if v})
            st.markdown("**Height distribution (m)**")
            st.write({"min": qr["height_min_m"], "mean": qr["height_mean_m"],
                      "max": qr["height_max_m"]})
            st.markdown("**Road classes**")
            st.write(qr["road_classes"])

        with tabs[3]:
            st.markdown("**Building-height provenance**")
            total = max(1, qr["counts"].get("buildings", 0))
            for src, n in sorted(qr["building_height_provenance"].items(),
                                 key=lambda kv: -kv[1]):
                st.write(f"`{src}` — {n:,} ({100*n/total:.1f}%), "
                         f"confidence {HEIGHT_CONFIDENCE[src]}")
            st.progress(min(1.0, qr["building_height_observed_pct"] / 100.0),
                        text=f"{qr['building_height_observed_pct']:.1f}% of heights are "
                             "OSM-observed; the rest are inferred or estimated")
            st.markdown("**Height model**")
            st.write({"levels → metres": cfg.level_height_m,
                      "generic fallback (m)": cfg.fallback_height_m,
                      "clamp (m)": [cfg.min_height_m, cfg.max_plausible_height_m]})
            st.markdown("**Data sources**")
            st.write({"geometry & tags": store["meta"]["license"],
                      "retrieved": store["meta"].get("built_at"),
                      "elevation/DEM": "queried for terrain analysis on demand",
                      "visual observations (Florence-2)": f"{len(agent.es.tables.get('observations', []))} grounded"})
            st.markdown("**Dropped during ingest**")
            st.write(qr["dropped"])
            st.caption("Set `colour buildings by = provenance` in the sidebar to see "
                       "measured vs estimated heights directly on the map.")

        with tabs[4]:
            n_obs = len(agent.es.tables.get("observations", []))
            florence_ok = Path(cfg.florence_model_path).exists()
            st.markdown("**Novelty levels implemented**")
            st.markdown(
                "- ✅ **1** Semantic interactive 3D digital twin from open data\n"
                f"- {'✅' if n_obs else '⚪'} **2** Florence-2 visual observations linked "
                f"to GIS entities ({n_obs} grounded)\n"
                "- ✅ **3** Natural language → executable spatial operations\n"
                "- ✅ **4** Agentic decomposition of multi-step questions\n"
                f"- {'✅' if n_obs else '⚪'} **5** Joint visual + geographic reasoning\n"
                "- ✅ **6** Explainable, provenance-aware map reasoning\n"
                "- ✅ **7** Conversational control of the 3D map")
            st.markdown("**Component roles**")
            st.write({
                "Florence-2": "visual understanding only (caption, detect, ground)",
                "Geospatial engine": "all distances, buffers, joins, routing, density",
                "Agent": "intent → plan → tools → verify → explain",
                "LLM": "not required; optional phrasing-only rewrite",
            })
            st.markdown("**Florence-2**")
            st.write({"model_path": cfg.florence_model_path,
                      "present on this machine": florence_ok,
                      "auto-download allowed": cfg.florence_allow_download,
                      "grounded observations": n_obs})
            with st.expander(f"GPU — configured device `{cfg.device}`"):
                st.json(cuda_report())
                try:
                    dev, note = resolve_device(cfg.device, cfg.allow_cpu_fallback)
                    st.success(f"resolves to **{dev}** ({note})")
                except RuntimeError as e:
                    st.error(str(e))
                st.caption("Only Florence-2 uses the GPU. The GIS engine, router, "
                           "planner and benchmark are pure CPU Python.")
            if not florence_ok:
                st.info("Florence-2 is absent here (it lives on the Linux server). "
                        "Stages 1–2 and 5–7 are unaffected; visual-grounding answers "
                        "will state that visual evidence is unavailable rather than "
                        "invent it.", icon="ℹ️")
            st.markdown("**Entity tables**")
            st.write(agent.es.counts())
            st.caption("Reasoning trace log: `logs/agent_traces.jsonl` · "
                       "benchmark: `python -m geotwin_agent benchmark`")


def extract_selected_id(event: Any) -> Optional[Tuple[str, str]]:
    if event is None:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return None
    objects = selection.get("objects") if hasattr(selection, "get") else getattr(selection, "objects", None)
    if not objects:
        return None
    priority = ["buildings", "pois", "roads", "parks", "vegetation", "water", "water_lines"]
    for layer_name in priority + [key for key in objects if key not in priority]:
        items = objects.get(layer_name) or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return layer_name, str(items[0]["id"])
    return None


if _running_in_streamlit() or __name__ == "__main__":
    render_app()
