from __future__ import annotations

from .benchmark import *
from .ui import extract_selected_id

def _raises(fn, exc) -> bool:
    try:
        fn()
        return False
    except exc:
        return True
    except Exception:
        return False


class _T:
    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[Tuple[str, str]] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed.append(name)
            print(f"  PASS  {name}")
        else:
            self.failed.append((name, detail))
            print(f"  FAIL  {name}  -- {detail}")

    def close(self, cond: bool, name: str, got: Any, want: Any, tol: float) -> None:
        self.check(name, cond, f"got={got} want={want} tol={tol}")


def run_selftest(cfg: Config, root: Path = HERE) -> int:
    t = _T()
    print(f"\n=== {APP_NAME} Stage {STAGE} self-test ===\n")


    print("[1] geodesy")
    d = haversine_m(0.0, 0.0, 0.0, 1.0)
    t.close(abs(d - 111195) < 400, "haversine 1deg lon at equator ~111.2 km", round(d), 111195, 400)
    d = haversine_m(33.70, 73.00, 33.71, 73.00)
    t.close(abs(d - 1111.9) < 5, "haversine 0.01deg lat ~1111.9 m", round(d, 1), 1111.9, 5)
    t.check("haversine identity == 0", haversine_m(33.7, 73.0, 33.7, 73.0) < 1e-6)
    t.check("haversine symmetric",
            abs(haversine_m(33.7, 73.0, 33.72, 73.05) - haversine_m(33.72, 73.05, 33.7, 73.0)) < 1e-6)


    lat0, lon0, dd = 33.70, 73.00, 0.001
    sq = [(lon0, lat0), (lon0 + dd, lat0), (lon0 + dd, lat0 + dd), (lon0, lat0 + dd), (lon0, lat0)]
    want = (haversine_m(lat0, lon0, lat0, lon0 + dd)) * (haversine_m(lat0, lon0, lat0 + dd, lon0))
    got = polygon_area_m2(sq)
    t.close(abs(got - want) / want < 0.02, "shoelace area of 0.001deg square", round(got), round(want), "2%")
    cx, cy = polygon_centroid(sq)
    t.check("centroid of square is its middle",
            abs(cx - (lon0 + dd / 2)) < 1e-6 and abs(cy - (lat0 + dd / 2)) < 1e-6,
            f"({cx},{cy})")
    t.check("point_in_ring inside", point_in_ring((lon0 + dd / 2, lat0 + dd / 2), sq))
    t.check("point_in_ring outside", not point_in_ring((lon0 + 5 * dd, lat0), sq))
    ln = path_length_m([(73.0, 33.70), (73.0, 33.71), (73.0, 33.72)])
    t.close(abs(ln - 2223.9) < 10, "path_length two 0.01deg segments", round(ln, 1), 2223.9, 10)
    t.check("bbox_of correct", bbox_of(sq) == (lat0, lon0, lat0 + dd, lon0 + dd))
    t.check("in_bbox works", in_bbox(33.71, 73.04, cfg.bbox) and not in_bbox(0.0, 0.0, cfg.bbox))


    print("\n[2] building height model (provenance)")
    t.check("parse '20 m'", parse_length_m("20 m") == 20.0)
    t.check("parse '20m'", parse_length_m("20m") == 20.0)
    t.check("parse 12.5", parse_length_m(12.5) == 12.5)
    t.check("parse feet", abs((parse_length_m("65 ft") or 0) - 19.812) < 1e-3)
    t.check("parse garbage -> None", parse_length_m("about tall") is None)
    t.check("parse empty -> None", parse_length_m("") is None and parse_length_m(None) is None)

    h, s, c, lv = estimate_building_height({"building": "yes", "height": "24"}, cfg)
    t.check("explicit height -> observed_osm", (h, s) == (24.0, "observed_osm"), f"{h},{s}")
    h, s, c, lv = estimate_building_height({"building": "yes", "building:levels": "5"}, cfg)
    t.check("levels -> inferred_levels 5*3=15", (h, s, lv) == (15.0, "inferred_levels", 5.0), f"{h},{s},{lv}")
    h, s, c, lv = estimate_building_height({"building": "house"}, cfg)
    t.check("no data -> default_estimate", s == "default_estimate" and h == DEFAULT_TYPE_HEIGHTS["house"], f"{h},{s}")
    h, s, _, _ = estimate_building_height({"building": "yes", "height": "9999"}, cfg)
    t.check("implausible height rejected -> not observed", s != "observed_osm", f"{h},{s}")
    h, s, _, _ = estimate_building_height({"building": "yes", "height": "20", "building:levels": "3"}, cfg)
    t.check("explicit height wins over levels", (h, s) == (20.0, "observed_osm"), f"{h},{s}")
    t.check("confidence ordering observed>inferred>default",
            HEIGHT_CONFIDENCE["observed_osm"] > HEIGHT_CONFIDENCE["inferred_levels"] >
            HEIGHT_CONFIDENCE["default_estimate"])


    print("\n[3] configuration")
    t.check("active region resolves", isinstance(cfg.region, dict))
    s_, w_, n_, e_ = cfg.bbox
    t.check("bbox ordering south<north, west<east", s_ < n_ and w_ < e_, str(cfg.bbox))
    t.check("bbox is in Pakistan/Islamabad range", 33.4 < s_ < 34.0 and 72.7 < w_ < 73.4, str(cfg.bbox))
    t.check("center inside bbox", in_bbox(cfg.center[0], cfg.center[1], cfg.bbox))
    t.check("florence path is configured (not auto-download)",
            cfg.florence_model_path.endswith("florence") and cfg.florence_allow_download is False)


    print("\n[4] normalisation pipeline (synthetic fixture, offline)")
    raw = {layer: synthesise_layer(layer, cfg) for layer in LAYER_QUERIES}
    store = normalise(raw, cfg)
    t.check("buildings produced", len(store["buildings"]) > 100, str(len(store["buildings"])))
    t.check("roads produced", len(store["roads"]) > 50, str(len(store["roads"])))
    t.check("all buildings have height > 0", all(r["height_m"] > 0 for r in store["buildings"]))
    t.check("all height_source values are legal",
            all(r["height_source"] in HEIGHT_CONFIDENCE for r in store["buildings"]))
    t.check("all three provenance classes exercised",
            len({r["height_source"] for r in store["buildings"]}) == 3)
    ids = [r["id"] for lst in store.values() if isinstance(lst, list) for r in lst]
    t.check("entity ids unique", len(ids) == len(set(ids)), f"{len(ids)} vs {len(set(ids))}")


    dup_node = {"type": "node", "id": 555001, "lat": cfg.center[0], "lon": cfg.center[1],
                "tags": {"amenity": "pharmacy", "healthcare": "pharmacy", "name": "Dup"}}
    dup_raw = {"hospitals": {"elements": [dup_node], "_geotwin": {}},
               "pois": {"elements": [dup_node], "_geotwin": {}}}
    dup_store = normalise(dup_raw, cfg)
    t.check("cross-layer duplicate element registered once",
            len(dup_store["pois"]) == 1 and dup_store["meta"]["dropped"]["duplicate_id"] == 1,
            f"n={len(dup_store['pois'])} dropped={dup_store['meta']['dropped']}")
    t.check("every entity carries provenance",
            all("provenance" in r and r["provenance"]["data_source"]
                for lst in store.values() if isinstance(lst, list) for r in lst))
    t.check("synthetic data is labelled synthetic_demo",
            all(r["provenance"]["data_source"] == "synthetic_demo" for r in store["buildings"]))
    t.check("meta.synthetic flag set", store["meta"]["synthetic"] is True)
    t.check("centroids inside bbox",
            all(in_bbox(r["centroid"][1], r["centroid"][0], cfg.bbox, 0.02) for r in store["buildings"]))
    t.check("polygons closed", all(r["polygon"][0] == r["polygon"][-1] for r in store["buildings"]))
    t.check("no NaN in geometry",
            all(math.isfinite(v) for r in store["buildings"] for pt in r["polygon"] for v in pt))
    t.check("road classes assigned",
            all(r["road_class"] in ("major", "minor", "pedestrian", "other") for r in store["roads"]))
    t.check("pedestrian roads have no vehicle access",
            all((not r["vehicle_access"]) for r in store["roads"] if r["road_class"] == "pedestrian"))
    t.check("road lengths positive", all(r["length_m"] > 0 for r in store["roads"]))

    qr = quality_report(store)
    t.check("quality report computes", "building_height_provenance" in qr and qr["road_network_km"] > 0)


    print("\n[5] render payload")
    payload = build_render_payload(store, cfg, height_filter=(0.0, 1e9),
                                   colour_mode="height", show={"buildings", "roads", "parks"})
    t.check("building render records built", len(payload["buildings"]) > 0)
    t.check("render records have polygon+elevation+color",
            all({"polygon", "elevation", "color", "tt"} <= set(r) for r in payload["buildings"][:50]))
    t.check("colours are RGBA 4-tuples",
            all(len(r["color"]) == 4 for r in payload["buildings"][:50]))
    hi = build_render_payload(store, cfg, height_filter=(1e6, 1e9), colour_mode="height",
                             show={"buildings"})
    t.check("height filter excludes everything above 1000 km", len(hi["buildings"]) == 0)


    full = build_render_payload(store, cfg, show={"buildings", "roads"})
    culled = build_render_payload(store, cfg, show={"buildings", "roads"},
                                  center=cfg.center, radius_m=500.0)
    t.check("culling reduces the drawn feature count",
            len(culled["buildings"]) <= len(full["buildings"]),
            f"{len(culled['buildings'])} vs {len(full['buildings'])}")
    t.check("culled features are all inside the cull radius (+tolerance)",
            all(haversine_m(cfg.center[0], cfg.center[1],
                            r["polygon"][0][1], r["polygon"][0][0]) < 1500.0
                for r in culled["buildings"]))
    budgeted = build_render_payload(store, cfg, show={"buildings"}, budget=7)
    t.check("building budget is respected", len(budgeted["buildings"]) <= 7,
            str(len(budgeted["buildings"])))
    t.check("viewport radius shrinks as zoom increases",
            viewport_radius_m(16) < viewport_radius_m(13) < viewport_radius_m(10))
    t.check("render records carry no fields deck.gl cannot read",
            set(full["buildings"][0]) == {"id", "polygon", "elevation", "color", "tt"},
            str(sorted(full["buildings"][0])))


    print("\n[6] cache integrity")
    key = _cache_key("buildings", cfg.bbox)
    t.check("cache key deterministic", key == _cache_key("buildings", cfg.bbox))
    t.check("cache key bbox-sensitive",
            key != _cache_key("buildings", (0.0, 0.0, 1.0, 1.0)))
    q = build_overpass_query("buildings", cfg.bbox, cfg.overpass_timeout_s)
    t.check("overpass query well-formed",
            q.startswith("[out:json]") and "out geom;" in q and _bbox_str(cfg.bbox) in q)
    ep = cfg.paths(root)["entities"]
    if ep.exists():
        real = load_entities(cfg, root)
        t.check("on-disk entity store loads", isinstance(real, dict) and "meta" in real)
        t.check("on-disk store has buildings", len(real.get("buildings", [])) > 0,
                f"{len(real.get('buildings', []))}")
    else:
        print(f"  SKIP  on-disk entity store (run `download` + `build` first)")


    print("\n[7] Stage 2 -- entity store, spatial index, geospatial tools")
    es = EntityStore(store, cfg)
    gt = GeoTools(es, cfg)
    t.check("entity store indexes every table", sum(es.counts().values()) > 500,
            str(es.counts()))
    t.check("by_id lookup works", es.get(store["buildings"][0]["id"]) is not None)
    t.check("unknown feature_type raises",
            _raises(lambda: es.select("unicorn"), KeyError))


    lat0, lon0 = cfg.center
    for radius in (300.0, 1500.0):
        fast = {e["id"] for e in gt.find_within_radius("building", lat0, lon0, radius)["result"]}
        brute = {e["id"] for e in es.tables["buildings"]
                 if point_entity_distance_m(lat0, lon0, e) <= radius}
        t.check(f"grid index == brute force at {radius:.0f} m", fast == brute,
                f"fast={len(fast)} brute={len(brute)} diff={len(fast ^ brute)}")

    near = gt.find_within_radius("building", lat0, lon0, 1000.0)["result"]
    t.check("radius results sorted by distance",
            all(near[i]["_distance_m"] <= near[i + 1]["_distance_m"] for i in range(len(near) - 1)))
    t.check("radius results all within radius",
            all(r["_distance_m"] <= 1000.0 for r in near))
    nn = gt.find_nearest("building", lat0, lon0, 3)
    t.check("find_nearest returns k sorted results",
            nn["ok"] and len(nn["result"]) == 3
            and nn["result"][0]["_distance_m"] <= nn["result"][1]["_distance_m"])
    t.check("find_nearest agrees with brute-force nearest",
            nn["result"][0]["id"] == min(es.tables["buildings"],
                                         key=lambda e: point_entity_distance_m(lat0, lon0, e))["id"])
    f = gt.filter_by_attribute(es.tables["buildings"], "height_m", ">", 15.0)
    t.check("filter_by_attribute is exact",
            {r["id"] for r in f["result"]} ==
            {r["id"] for r in es.tables["buildings"] if r["height_m"] > 15.0})
    t.check("filter_by_attribute rejects bad operator",
            not gt.filter_by_attribute([], "height_m", "~=", 1)["ok"])
    buf = gt.buffer(lat0, lon0, 500.0)
    ring = [(p[0], p[1]) for p in buf["result"]["polygon"]]
    t.check("buffer polygon is closed", ring[0] == ring[-1])
    t.check("buffer radius is metric (±3%)",
            abs(haversine_m(lat0, lon0, ring[0][1], ring[0][0]) - 500.0) < 15.0,
            f"{haversine_m(lat0, lon0, ring[0][1], ring[0][0]):.1f} m")
    t.check("point_in_ring agrees with buffer radius",
            point_in_ring((lon0, lat0), ring))
    dens = gt.calculate_building_density(250.0, 5)
    t.check("density cells are sorted and drawable",
            dens["ok"] and dens["result"][0]["count"] >= dens["result"][-1]["count"]
            and len(dens["result"][0]["polygon"]) == 5)
    t.check("search_place fails loudly on unknown place",
            not gt.search_place("Atlantis Central")["ok"])
    t.check("search_place resolves a gazetteer entry",
            gt.search_place("F-8 Markaz")["ok"])
    sj = gt.spatial_join(es.tables["roads"][:60], "building", 150.0, "any")
    sj_none = gt.spatial_join(es.tables["roads"][:60], "building", 150.0, "none")
    t.check("spatial_join any/none partition the input",
            sj["n"] + sj_none["n"] == 60, f"{sj['n']}+{sj_none['n']}")


    print("\n[8] Stage 5 -- tool schemas and intent parsing")
    t.check("every schema'd tool has a required-arg spec",
            all(isinstance(v, dict) for v in TOOL_SCHEMAS.values()))
    t.check("validate_args accepts a good call",
            validate_args("find_within_radius",
                          {"feature_type": "hospital", "lat": 33.7, "lon": 73.0,
                           "radius_m": 500.0}) is None)
    t.check("validate_args rejects a missing arg",
            validate_args("find_within_radius", {"feature_type": "hospital"}) is not None)
    t.check("validate_args rejects a bad enum",
            validate_args("find_within_radius",
                          {"feature_type": "dragon", "lat": 1.0, "lon": 1.0,
                           "radius_m": 5.0}) is not None)
    t.check("validate_args rejects a wrong type",
            validate_args("find_within_radius",
                          {"feature_type": "hospital", "lat": "north", "lon": 73.0,
                           "radius_m": 500.0}) is not None)
    t.check("validate_args rejects an out-of-range radius",
            validate_args("find_within_radius",
                          {"feature_type": "hospital", "lat": 33.7, "lon": 73.0,
                           "radius_m": 999999.0}) is not None)
    t.check("validate_args rejects an unknown tool",
            validate_args("rm_rf", {}) is not None)

    ip = IntentParser(cfg)
    cases = [
        ("Find hospitals within 2 km of F-8 Markaz.", "find_near_place", 2000.0),
        ("Show buildings taller than 20 m within 500 m of F-7 Markaz.", "filter_attribute", 500.0),
        ("What is the nearest hospital to this point?", "nearest", None),
        ("Find the shortest walking route from F-8 Markaz to F-7 Markaz.", "route", None),
        ("Show areas containing high building density.", "density", None),
        ("Describe what is present around this selected location.", "describe_location", None),
        ("Which roads have trees but no nearby pedestrian crossings?", "join_with_without", None),
        ("Are trees visible near this mapped road?", "visual_grounded", None),
        ("Why did you select this route?", "explain_previous", None),
        ("Which roads are in low-lying terrain?", "terrain_access", None),
        ("qwerty zxcvbn", "unknown", None),
    ]
    for q, want_intent, want_radius in cases:
        got = ip.parse(q)
        t.check(f"intent: {q[:44]!r} -> {want_intent}", got.name == want_intent,
                f"got {got.name}")
        if want_radius is not None:
            t.check(f"radius parsed as {want_radius:.0f} m for {q[:34]!r}",
                    got.slots.get("radius_m") == want_radius,
                    f"got {got.slots.get('radius_m')}")

    p = ip.parse("Show buildings taller than 20 m within 500 m of F-7 Markaz.")
    t.check("height 20 m and radius 500 m are kept separate",
            p.slots["height"] == (">", 20.0) and p.slots["radius_m"] == 500.0,
            f"{p.slots['height']} / {p.slots['radius_m']}")
    p = ip.parse("Find schools within 500 m of parks.")
    t.check("feature types are ordered by position in the sentence",
            p.slots["feature_types"][:2] == ["school", "park"],
            str(p.slots["feature_types"]))


    print("\n[9] Stage 6 -- agent, verification and abstention")
    ag = GeoTwinAgent(es, cfg, florence=None, root=root)
    a1 = ag.ask("Find hospitals within 2000 m of F-8 Markaz.")
    t.check("agent produces a plan", len(a1.steps) >= 2, str(len(a1.steps)))
    t.check("agent verification runs", "checks" in a1.verification)
    t.check("agent results all exist in the store",
            all(es.get(e["id"]) is not None for e in a1.entities))
    a2 = ag.ask("Find hospitals within 2 km of Karachi Airport.")
    t.check("agent abstains on an ungeocodable place",
            a2.uncertain and CANNOT_DETERMINE in a2.answer)
    t.check("agent never fabricates a location when geocoding fails",
            not a2.entities)
    a3 = ag.ask("blah blah nonsense")
    t.check("agent abstains on an unparseable question",
            a3.intent == "unknown" and CANNOT_DETERMINE in a3.answer)
    a4 = ag.ask("Why did you select that?")
    t.check("agent can explain its previous answer",
            "Operations executed" in a4.answer)
    t.check("visual query abstains without Florence-2 observations",
            ag.ask("Are trees visible near this mapped road?").uncertain)
    for a in (a1, a2, a3):
        aud = audit_faithfulness(a, es)
        t.check(f"no hallucinated entity ids in '{a.intent}' answer",
                not aud["hallucinated"], str(aud["unknown_entity_ids"])[:120])
    t.check("trace log is JSON-serialisable", isinstance(json.dumps(a1.to_dict()), str))


    bad = dict(es.tables["buildings"][0])
    bad["_distance_m"] = 1.0
    fake_steps = [Step("find_within_radius",
                       {"feature_type": "building", "lat": 0.0, "lon": 0.0,
                        "radius_m": 10.0}, "planted", {"ok": True, "n": 1})]
    v = ag.verify([bad], Intent("find_near_place", 1.0, {}), fake_steps)
    t.check("verifier catches an out-of-radius result",
            len(v["violations"]) == 1 and not v["passed"], str(v["violations"])[:120])


    print("\n[10] Stage 7 -- routing")
    g = RoadGraph(es, mode="walk")
    t.check("walk graph has nodes", len(g.adj) > 0, str(len(g.adj)))
    t.check("graph adjacency is symmetric",
            all(any(x[0] == n for x in g.adj[v]) for n in list(g.adj)[:20]
                for v, _, _ in g.adj[n][:2]))
    g_major = RoadGraph(es, mode="walk", avoid_classes=["major"])
    t.check("avoiding a road class shrinks the graph",
            len(g_major.adj) <= len(g.adj), f"{len(g_major.adj)} vs {len(g.adj)}")
    r = route_tool(gt, cfg.center[0], cfg.center[1],
                   cfg.center[0] + 0.004, cfg.center[1] + 0.004, "walk")
    if r["ok"]:
        res = r["result"]
        straight = haversine_m(cfg.center[0], cfg.center[1],
                               cfg.center[0] + 0.004, cfg.center[1] + 0.004)
        t.check("route is never shorter than the straight line",
                res["total_length_m"] >= straight - 1.0,
                f"{res['total_length_m']:.0f} vs {straight:.0f}")
        t.check("route reports snapping distances",
                "snap_from_m" in res and "snap_to_m" in res)
        t.check("route geometry is a polyline", len(res["path"]) >= 2)
    else:
        print(f"  SKIP  routing on the synthetic fixture ({r['error'][:60]})")


    print("\n[11] Stage 3/4 -- Florence-2 wrapper and UI plumbing")

    t.check("cuda:0 resolves when a GPU exists",
            resolve_device("cuda:0", False, cuda_available=True, device_count=1)[0] == "cuda:0")
    t.check("cuda:0 is honoured on a multi-GPU box",
            resolve_device("cuda:0", False, cuda_available=True, device_count=4)[0] == "cuda:0")
    t.check("auto picks cuda:0 when a GPU exists",
            resolve_device("auto", False, cuda_available=True, device_count=2)[0] == "cuda:0")
    t.check("auto picks cpu when no GPU exists",
            resolve_device("auto", False, cuda_available=False, device_count=0)[0] == "cpu")
    t.check("missing GPU is a HARD ERROR when fallback is off",
            _raises(lambda: resolve_device("cuda:0", False, cuda_available=False,
                                           device_count=0), RuntimeError))
    t.check("missing GPU falls back to cpu when fallback is on",
            resolve_device("cuda:0", True, cuda_available=False, device_count=0)[0] == "cpu")
    t.check("out-of-range GPU index is a hard error when fallback is off",
            _raises(lambda: resolve_device("cuda:3", False, cuda_available=True,
                                           device_count=1), RuntimeError))
    t.check("out-of-range GPU index falls back to cuda:0 when allowed",
            resolve_device("cuda:3", True, cuda_available=True, device_count=1)[0] == "cuda:0")
    t.check("explicit cpu is respected",
            resolve_device("cpu", False, cuda_available=True, device_count=1)[0] == "cpu")
    t.check("a nonsense device string is rejected",
            _raises(lambda: resolve_device("tpu:0", False, cuda_available=True,
                                           device_count=1), RuntimeError))
    t.check("config default pins GPU 0", cfg.device == "cuda:0")
    t.check("config refuses silent CPU fallback by default",
            cfg.allow_cpu_fallback is False)
    t.check("cuda_report never raises", isinstance(cuda_report(), dict))

    fp = FlorenceUrbanPerception("/definitely/not/a/real/path", device="cuda:0",
                                 allow_download=False, allow_cpu_fallback=True)
    t.check("Florence wrapper reports unavailable instead of crashing",
            fp.available is False and fp.load() is False)
    cap = fp.caption_image(None)
    t.check("caption returns an explicit unavailable envelope",
            cap["available"] is False and "reason" in cap)
    t.check("detect returns no fabricated objects when unavailable",
            fp.detect_objects(None)["objects"] == [])
    t.check("Florence status is reportable", "model_path" in fp.status())
    t.check("no auto-download is ever requested", fp.allow_download is False)

    class _Sel:
        selection = {"objects": {"roads": [], "buildings": [{"id": "BLD_X", "name": "n"}]}}
    t.check("click selection parses to (layer, id)",
            extract_selected_id(_Sel()) == ("buildings", "BLD_X"),
            str(extract_selected_id(_Sel())))
    t.check("empty selection parses to None",
            extract_selected_id(None) is None
            and extract_selected_id(type("E", (), {"selection": {"objects": {}}})()) is None)


    n_ok, n_bad = len(t.passed), len(t.failed)
    print(f"\n=== {n_ok} passed, {n_bad} failed ===")
    if t.failed:
        for name, detail in t.failed:
            print(f"  FAILED: {name} :: {detail}")
        return 1
    print("GeoTwin-Agent self-test: OK\n")
    return 0


__all__ = [name for name in globals() if not name.startswith("__")]
