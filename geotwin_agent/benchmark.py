from __future__ import annotations

from .agent import *

def _ref_within(es: EntityStore, ft: str, lat: float, lon: float, r: float) -> set:

    table, pred = FEATURE_TYPES[ft]
    out = set()
    for e in es.tables[table]:
        if not pred(e):
            continue
        if point_entity_distance_m(lat, lon, e) <= r:
            out.add(e["id"])
    return out


def _ref_geom_dist(a: Dict[str, Any], b: Dict[str, Any]) -> float:


    ga = a.get("polygon") or a.get("path") or [a["centroid"]]
    return min(point_entity_distance_m(p[1], p[0], b) for p in ga)


def build_benchmark(es: EntityStore, cfg: Config) -> List[Dict[str, Any]]:


    g = cfg.gazetteer
    f8 = g.get("F-8 Markaz", [33.705, 72.995])
    f7 = g.get("F-7 Markaz (Jinnah Super)", [33.718, 73.053])
    blue = g.get("Blue Area (Jinnah Avenue)", [33.716, 73.064])
    B: List[Dict[str, Any]] = []


    B.append({"id": "A1", "category": "A_attribute",
              "query": "Show buildings taller than 20 m.",
              "expect_intent": "filter_attribute",
              "expect_tools": {"find_features", "filter_by_attribute"},
              "expect_args": {"value": 20.0},
              "ref": {e["id"] for e in es.tables["buildings"] if e["height_m"] > 20.0}})
    B.append({"id": "A2", "category": "A_attribute",
              "query": "Show buildings taller than 40 m.",
              "expect_intent": "filter_attribute",
              "expect_tools": {"find_features", "filter_by_attribute"},
              "expect_args": {"value": 40.0},
              "ref": {e["id"] for e in es.tables["buildings"] if e["height_m"] > 40.0}})


    B.append({"id": "B1", "category": "B_proximity",
              "query": "Find hospitals within 2 km of F-8 Markaz.",
              "expect_intent": "find_near_place",
              "expect_tools": {"search_place", "buffer", "find_within_radius"},
              "expect_args": {"radius_m": 2000.0},
              "ref": _ref_within(es, "hospital", f8[0], f8[1], 2000.0)})
    B.append({"id": "B2", "category": "B_proximity",
              "query": "Find schools within 1 km of F-7 Markaz.",
              "expect_intent": "find_near_place",
              "expect_tools": {"search_place", "buffer", "find_within_radius"},
              "expect_args": {"radius_m": 1000.0},
              "ref": _ref_within(es, "school", f7[0], f7[1], 1000.0)})
    B.append({"id": "B3", "category": "B_proximity",
              "query": "Show parks within 800 m of Blue Area.",
              "expect_intent": "find_near_place",
              "expect_tools": {"search_place", "buffer", "find_within_radius"},
              "expect_args": {"radius_m": 800.0},
              "ref": _ref_within(es, "park", blue[0], blue[1], 800.0)})


    nearest_h = sorted(es.select("hospital"),
                       key=lambda e: point_entity_distance_m(f8[0], f8[1], e))[:1]
    B.append({"id": "C1", "category": "C_nearest",
              "query": "What is the nearest hospital to F-8 Markaz?",
              "expect_intent": "nearest",
              "expect_tools": {"search_place", "find_nearest"},
              "expect_args": {},
              "ref": {e["id"] for e in nearest_h}})


    big_park = max((p for p in es.tables["parks"] if p.get("polygon")),
                   key=lambda p: p.get("area_m2", 0), default=None)
    if big_park:
        ring = [(q[0], q[1]) for q in big_park["polygon"]]
        B.append({"id": "D1", "category": "D_topological",
                  "query": f"Which buildings are inside {big_park.get('name') or 'this park'}?",
                  "expect_intent": "inside_area",
                  "expect_tools": {"find_features", "spatial_intersection"},
                  "expect_args": {},
                  "ref": {b["id"] for b in es.tables["buildings"]
                          if point_in_ring((b["centroid"][0], b["centroid"][1]), ring)}})


    school_ids = {s["id"] for s in es.select("school")
                  if any(_ref_geom_dist(s, p) <= 500.0 for p in es.tables["parks"])}
    B.append({"id": "E1", "category": "E_multi_condition",
              "query": "Find schools within 500 m of parks.",
              "expect_intent": "find_near_place",
              "expect_tools": {"find_features", "spatial_join"},
              "expect_args": {},
              "ref": school_ids, "soft": True})


    B.append({"id": "F1", "category": "F_routing",
              "query": "Find the shortest walking route from F-8 Markaz to F-7 Markaz.",
              "expect_intent": "route", "expect_tools": {"route"},
              "expect_args": {"mode": "walk"}, "ref": None,
              "check": "route_exists"})
    B.append({"id": "F2", "category": "F_routing",
              "query": "Find a walking route from F-7 Markaz to Blue Area avoiding major roads.",
              "expect_intent": "route", "expect_tools": {"route"},
              "expect_args": {"mode": "walk", "avoid": ["major"]}, "ref": None,
              "check": "route_avoids_major"})


    B.append({"id": "G1", "category": "G_visual",
              "query": "Are trees visible near this mapped road?",
              "expect_intent": "visual_grounded", "expect_tools": set(),
              "expect_args": {}, "ref": None,
              "check": "abstains_without_observations"})


    ref_h = set()
    majors = es.select("major_road")
    for b in es.tables["buildings"]:
        if b["height_m"] <= 20.0:
            continue
        if not any(_ref_geom_dist(b, p) <= 300.0 for p in es.tables["parks"]):
            continue
        if not any(_ref_geom_dist(b, r) <= 300.0 for r in majors):
            ref_h.add(b["id"])
    B.append({"id": "H1", "category": "H_compositional",
              "query": "Find tall buildings taller than 20 m near parks but more than "
                       "300 m from major roads.",
              "expect_intent": "multi_constraint",
              "expect_tools": {"find_features", "filter_by_attribute", "spatial_join"},
              "expect_args": {}, "ref": ref_h, "soft": True})


    B.append({"id": "X1", "category": "X_abstention",
              "query": "Find hospitals within 2 km of Karachi Airport.",
              "expect_intent": "find_near_place", "expect_tools": {"search_place"},
              "expect_args": {}, "ref": None, "check": "must_abstain"})
    B.append({"id": "X2", "category": "X_abstention",
              "query": "Which roads will be flooded next week?",
              "expect_intent": "terrain_access", "expect_tools": set(),
              "expect_args": {}, "ref": None, "check": "must_abstain"})
    return B


def _f1(pred: set, ref: set) -> Tuple[float, float, float]:
    if not pred and not ref:
        return (1.0, 1.0, 1.0)
    tp = len(pred & ref)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(ref) if ref else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return (p, r, f)


def audit_faithfulness(ans: AgentAnswer, es: EntityStore) -> Dict[str, Any]:


    ids = set(re.findall(r"\b(?:BLD|RD|POI|PRK|WAT|VEG|OBS)_[A-Za-z0-9]+\b", ans.answer))
    bad_ids = [i for i in ids if es.get(i) is None]
    nums_text = set(re.findall(r"\d+(?:\.\d+)?", ans.answer))
    evidence_blob = json.dumps(ans.evidence) + json.dumps(
        [{"n": (s.result or {}).get("n"), "a": s.args} for s in ans.steps])
    nums_ev = set(re.findall(r"\d+(?:\.\d+)?", evidence_blob))

    unsupported = []
    for n in nums_text:
        if n in nums_ev:
            continue
        try:
            fv = float(n)
        except ValueError:
            continue
        if any(abs(fv - float(m)) < max(1.0, 0.02 * fv) for m in nums_ev if _isnum(m)):
            continue
        unsupported.append(n)
    return {"unknown_entity_ids": bad_ids, "unsupported_numbers": unsupported[:10],
            "hallucinated": bool(bad_ids)}


def _isnum(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def run_benchmark(cfg: Config, root: Path = HERE, verbose: bool = False) -> Dict[str, Any]:
    store = load_entities(cfg, root)
    if not store:
        raise RuntimeError("no entity store -- run `download` then `build` first")
    es = EntityStore(store, cfg)
    agent = GeoTwinAgent(es, cfg, florence=make_florence(cfg), root=root)
    cases = build_benchmark(es, cfg)
    rows: List[Dict[str, Any]] = []
    for c in cases:
        t0 = time.time()
        ans = agent.ask(c["query"])
        latency = (time.time() - t0) * 1000.0
        used = {s.tool for s in ans.steps}
        intent_ok = (ans.intent == c["expect_intent"])
        tool_ok = c["expect_tools"] <= used if c["expect_tools"] else True
        arg_ok = True
        for k, v in (c.get("expect_args") or {}).items():
            found = any(s.args.get(k) == v or
                        (isinstance(v, list) and list(s.args.get(k) or []) == v)
                        for s in ans.steps)
            arg_ok = arg_ok and found
        exec_ok = all(s.ok for s in ans.steps) if ans.steps else (ans.uncertain or bool(ans.answer))
        pred = {e.get("id") for e in ans.entities if e.get("id")}
        p = r = f = None
        if c.get("ref") is not None:
            p, r, f = _f1(pred, c["ref"])
        check_ok = None
        chk = c.get("check")
        if chk == "route_exists":
            check_ok = "route" in ans.map_actions
        elif chk == "route_avoids_major":
            rt = ans.map_actions.get("route")
            check_ok = bool(rt) and "major" in (rt or {}).get("avoided", [])
        elif chk == "must_abstain":
            check_ok = ans.uncertain and CANNOT_DETERMINE in ans.answer
        elif chk == "abstains_without_observations":
            check_ok = (len(es.tables.get("observations", [])) > 0) or ans.uncertain
        audit = audit_faithfulness(ans, es)
        rows.append({
            "id": c["id"], "category": c["category"], "query": c["query"],
            "intent_expected": c["expect_intent"], "intent_got": ans.intent,
            "intent_ok": intent_ok, "tool_ok": tool_ok, "arg_ok": arg_ok,
            "exec_ok": exec_ok, "verified": ans.verification["passed"],
            "precision": p, "recall": r, "f1": f, "n_pred": len(pred),
            "n_ref": (len(c["ref"]) if c.get("ref") is not None else None),
            "check": chk, "check_ok": check_ok,
            "hallucinated": audit["hallucinated"],
            "unsupported_numbers": audit["unsupported_numbers"],
            "latency_ms": round(latency, 1), "uncertain": ans.uncertain,
        })
        if verbose:
            print(f"  {c['id']:<3} {c['category']:<18} intent={'OK' if intent_ok else 'XX'} "
                  f"tools={'OK' if tool_ok else 'XX'} args={'OK' if arg_ok else 'XX'} "
                  f"f1={'-' if f is None else f'{f:.2f}'} "
                  f"check={'-' if check_ok is None else ('OK' if check_ok else 'XX')} "
                  f"{latency:6.0f} ms")

    def _mean(key, filt=lambda r: True):
        vals = [r[key] for r in rows if filt(r) and r[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    checks = [r for r in rows if r["check_ok"] is not None]
    summary = {
        "n_queries": len(rows),
        "intent_accuracy": _mean("intent_ok"),
        "tool_selection_accuracy": _mean("tool_ok"),
        "argument_accuracy": _mean("arg_ok"),
        "execution_success_rate": _mean("exec_ok"),
        "verification_pass_rate": _mean("verified"),
        "spatial_f1_mean": _mean("f1"),
        "spatial_precision_mean": _mean("precision"),
        "spatial_recall_mean": _mean("recall"),
        "behavioural_check_pass_rate": (round(sum(1 for r in checks if r["check_ok"]) /
                                              len(checks), 4) if checks else None),
        "hallucination_rate": round(sum(1 for r in rows if r["hallucinated"]) / len(rows), 4),
        "abstention_when_required": (
            round(sum(1 for r in rows if r["check"] == "must_abstain" and r["check_ok"]) /
                  max(1, sum(1 for r in rows if r["check"] == "must_abstain")), 4)),
        "latency_ms_mean": _mean("latency_ms"),
        "latency_ms_max": max((r["latency_ms"] for r in rows), default=None),
        "by_category": {},
    }
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        summary["by_category"][cat] = {
            "n": len(sub),
            "intent_accuracy": round(sum(1 for r in sub if r["intent_ok"]) / len(sub), 3),
            "f1": (round(sum(r["f1"] for r in sub if r["f1"] is not None) /
                         max(1, sum(1 for r in sub if r["f1"] is not None)), 3)
                   if any(r["f1"] is not None for r in sub) else None),
        }
    out = {"summary": summary, "rows": rows,
           "region": cfg.active_region, "entity_counts": es.counts(),
           "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    p = cfg.paths(root)["logs"] / "benchmark_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    LOG.info("benchmark written to %s", p)
    return out


__all__ = [name for name in globals() if not name.startswith("__")]
