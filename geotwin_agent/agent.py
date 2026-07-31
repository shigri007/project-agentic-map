from __future__ import annotations

from .vision import *

TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "search_place":              {"name": {"type": "str", "required": True}},
    "get_entity":                {"entity_id": {"type": "str", "required": True}},
    "find_features":             {"feature_type": {"type": "str", "required": True,
                                                   "enum": list(FEATURE_TYPES)}},
    "find_within_radius":        {"feature_type": {"type": "str", "required": True,
                                                   "enum": list(FEATURE_TYPES)},
                                  "lat": {"type": "float", "required": True},
                                  "lon": {"type": "float", "required": True},
                                  "radius_m": {"type": "float", "required": True,
                                               "min": 1.0, "max": 20000.0}},
    "find_nearest":              {"feature_type": {"type": "str", "required": True,
                                                   "enum": list(FEATURE_TYPES)},
                                  "lat": {"type": "float", "required": True},
                                  "lon": {"type": "float", "required": True},
                                  "k": {"type": "int", "required": False, "min": 1, "max": 50}},
    "filter_by_attribute":       {"field": {"type": "str", "required": True},
                                  "op": {"type": "str", "required": True,
                                         "enum": [">", ">=", "<", "<=", "==", "!=", "in"]},
                                  "value": {"type": "any", "required": True}},
    "buffer":                    {"lat": {"type": "float", "required": True},
                                  "lon": {"type": "float", "required": True},
                                  "radius_m": {"type": "float", "required": True}},
    "distance":                  {"a_id": {"type": "str", "required": True},
                                  "b_id": {"type": "str", "required": True}},
    "spatial_join":              {"right_type": {"type": "str", "required": True,
                                                 "enum": list(FEATURE_TYPES)},
                                  "max_distance_m": {"type": "float", "required": True},
                                  "mode": {"type": "str", "required": False,
                                           "enum": ["any", "none"]}},
    "spatial_intersection":      {"polygon": {"type": "list", "required": True}},
    "calculate_area":            {"entity_id": {"type": "str", "required": True}},
    "calculate_building_density": {"cell_m": {"type": "float", "required": False},
                                   "top_k": {"type": "int", "required": False}},
    "find_roads_near_feature":   {"entity_id": {"type": "str", "required": True},
                                  "radius_m": {"type": "float", "required": False}},
    "find_pois_near_feature":    {"entity_id": {"type": "str", "required": True},
                                  "radius_m": {"type": "float", "required": False}},
    "describe_location":         {"lat": {"type": "float", "required": True},
                                  "lon": {"type": "float", "required": True},
                                  "radius_m": {"type": "float", "required": False}},
    "route":                     {"from_lat": {"type": "float", "required": True},
                                  "from_lon": {"type": "float", "required": True},
                                  "to_lat": {"type": "float", "required": True},
                                  "to_lon": {"type": "float", "required": True},
                                  "mode": {"type": "str", "required": False,
                                           "enum": ["walk", "drive"]},
                                  "avoid": {"type": "list", "required": False}},
    "terrain_susceptibility":    {"lat": {"type": "float", "required": True},
                                  "lon": {"type": "float", "required": True},
                                  "radius_m": {"type": "float", "required": False}},
    "analyze_image_with_florence": {"image_path": {"type": "str", "required": True},
                                    "task": {"type": "str", "required": False}},
    "find_observations_near":    {"lat": {"type": "float", "required": True},
                                  "lon": {"type": "float", "required": True},
                                  "radius_m": {"type": "float", "required": True},
                                  "object_type": {"type": "str", "required": False}},
    "highlight_map_objects":     {"entity_ids": {"type": "list", "required": True}},
    "zoom_to_results":           {"entity_ids": {"type": "list", "required": True}},
}


def validate_args(tool: str, args: Dict[str, Any]) -> Optional[str]:

    schema = TOOL_SCHEMAS.get(tool)
    if schema is None:
        return f"unknown tool '{tool}'"
    for k, spec in schema.items():
        if spec.get("required") and k not in args:
            return f"{tool}: missing required argument '{k}'"
    for k, v in args.items():
        spec = schema.get(k)
        if spec is None:
            return f"{tool}: unexpected argument '{k}'"
        t = spec["type"]
        if t == "float" and not isinstance(v, (int, float)):
            return f"{tool}.{k}: expected number, got {type(v).__name__}"
        if t == "int" and not isinstance(v, int):
            return f"{tool}.{k}: expected int, got {type(v).__name__}"
        if t == "str" and not isinstance(v, str):
            return f"{tool}.{k}: expected str, got {type(v).__name__}"
        if t == "list" and not isinstance(v, (list, tuple)):
            return f"{tool}.{k}: expected list, got {type(v).__name__}"
        if "enum" in spec and v not in spec["enum"]:
            return f"{tool}.{k}: '{v}' not in {spec['enum']}"
        if "min" in spec and isinstance(v, (int, float)) and v < spec["min"]:
            return f"{tool}.{k}: {v} < min {spec['min']}"
        if "max" in spec and isinstance(v, (int, float)) and v > spec["max"]:
            return f"{tool}.{k}: {v} > max {spec['max']}"
    return None


import re

INTENTS = [
    "find_near_place", "filter_attribute", "nearest", "inside_area",
    "multi_constraint", "route", "visual_grounded", "describe_location",
    "density", "join_with_without", "terrain_access", "explain_previous", "unknown",
]

_TYPE_WORDS = [
    (r"\bhospitals?\b|\bclinics?\b|\bmedical\b|\bpims\b", "hospital"),
    (r"\bschools?\b|\bcolleges?\b|\buniversit(y|ies)\b|\beducation\b", "school"),
    (r"\bparks?\b|\bgardens?\b|\bgreen space", "park"),
    (r"\bmajor roads?\b|\bhighways?\b|\bmain roads?\b", "major_road"),
    (r"\bpedestrian (roads?|paths?|ways?)\b|\bfootpaths?\b|\bsidewalks?\b", "pedestrian_road"),
    (r"\bcrossings?\b|\bzebra\b", "crossing"),
    (r"\bbus stops?\b", "bus_stop"),
    (r"\broads?\b|\bstreets?\b", "road"),
    (r"\btrees?\b", "tree"),
    (r"\bvegetations?\b|\bgreenery\b", "vegetation"),
    (r"\bwater\b|\brivers?\b|\bstreams?\b|\blakes?\b", "water"),
    (r"\bbuildings?\b|\bstructures?\b", "building"),
]

_UNIT = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
         "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
         "kilometre": 1000.0, "kilometres": 1000.0}


def _find_types(q: str) -> List[str]:


    hits: List[Tuple[int, str]] = []
    for pat, name in _TYPE_WORDS:
        m = re.search(pat, q)
        if m and name not in {n for _, n in hits}:
            hits.append((m.start(), name))
    hits.sort(key=lambda t: t[0])
    return [n for _, n in hits]


_NUM_UNIT = r"(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?|m|meters?|metres?)\b"


def _find_distance(q: str, default: Optional[float] = None,
                   avoid_value: Optional[float] = None) -> Optional[float]:


    def _val(m: "re.Match") -> float:
        return float(m.group(1)) * _UNIT.get(m.group(2).rstrip("s"), 1.0)


    m = re.search(r"(?:with\s?in|inside|radius of|up to|closer than|no more than)\s+" + _NUM_UNIT, q)
    if m:
        return _val(m)

    m = re.search(_NUM_UNIT + r"\s*(?:of|from|around|away|to)\b", q)
    if m:
        return _val(m)

    for m in re.finditer(_NUM_UNIT, q):
        v = _val(m)
        if avoid_value is not None and abs(v - avoid_value) < 1e-6:
            continue
        return v
    return default


def _find_height(q: str) -> Optional[Tuple[str, float]]:
    m = re.search(r"(tall(?:er)?|high(?:er)?|above|over|more than|greater than)\D{0,12}"
                  r"(\d+(?:\.\d+)?)\s*(m|meters?|metres?)?", q)
    if m:
        return (">", float(m.group(2)))
    m = re.search(r"(short(?:er)?|low(?:er)?|below|under|less than)\D{0,12}"
                  r"(\d+(?:\.\d+)?)\s*(m|meters?|metres?)?", q)
    if m:
        return ("<", float(m.group(2)))
    return None


def _find_place(q: str, cfg: Config) -> Optional[str]:

    ql = q.lower()
    best = None
    for k in cfg.gazetteer:
        base = k.lower().split(" (")[0]
        if base in ql:
            if best is None or len(base) > len(best):
                best = base
    if best:
        return best
    m = re.search(r"\b([a-z]-\d{1,2}(?:/\d)?)\s*(markaz|sector)?\b", ql)
    if m:
        return (m.group(1) + (" " + m.group(2) if m.group(2) else "")).strip()
    m = re.search(r"\b(?:near|around|of|from|to|in|at|inside|within|contained in)\s+"
                  r"([A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,3})", q)
    if m:
        return m.group(1).strip()


    m = re.search(r"(?:near|around|of|from|to|in|at|inside|within)\s+"
                  r"([^\x00-\x7F][^\s,.?!]*(?:\s+[^\s,.?!]+){0,2})", q)
    if m:
        return m.group(1).strip(" ?.!,")
    return None


@dataclass
class Intent:
    name: str
    confidence: float
    slots: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    raw: str = ""


class IntentParser:


    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def parse(self, query: str, has_selection: bool = False) -> Intent:
        q = " " + query.lower().strip() + " "
        types = _find_types(q)
        place = _find_place(query, self.cfg)

        height = _find_height(q)
        dist = _find_distance(q, avoid_value=(height[1] if height else None))
        slots: Dict[str, Any] = {"feature_types": types, "place": place,
                                 "radius_m": dist, "height": height,
                                 "use_selection": bool(re.search(
                                     r"\bthis (point|location|building|hospital|place|area)\b"
                                     r"|\bselected\b|\bhere\b", q))}
        notes: List[str] = []

        if re.search(r"\bwhy\b.*\b(you|this|that|select|show|choose|route)\b|\bwhich route is better\b", q):
            return Intent("explain_previous", 0.9, slots, ["re-explains the previous answer"], query)

        if re.search(r"\broute\b|\bwalk(ing)? (from|route|path)\b|\bhow (do|can) i get\b"
                     r"|\bshortest (path|route|way)\b|\bfrom .+ to \b", q):
            slots["mode"] = "walk" if re.search(r"\bwalk|pedestrian|on foot\b", q) else "drive"
            slots["avoid"] = ["major"] if re.search(
                r"avoid(ing)? (the )?(major|main|highway|big) ", q) else []
            m = re.search(r"from\s+(.+?)\s+to\s+(.+?)(?:[.?]|$)", query, re.I)
            if m:
                slots["from_place"] = m.group(1).strip()
                slots["to_place"] = m.group(2).strip()
            return Intent("route", 0.9, slots, notes, query)

        if re.search(r"\bflood\w*\b|\blow[- ]lying\b|\bterrain\b|\belevation\b|\binundat", q):
            notes.append("terrain question -- answered as relative elevation, not flood extent")
            return Intent("terrain_access", 0.8, slots, notes, query)

        if re.search(r"\bdensity\b|\bdense\b|\bbuilt[- ]up\b|\bcrowded\b", q):
            return Intent("density", 0.85, slots, notes, query)

        if re.search(r"\bwhat('| i)?s (around|near|here|nearby)\b|\bdescribe\b|\btell me about\b", q):
            return Intent("describe_location", 0.85, slots, notes, query)

        if re.search(r"\bvisible\b|\bstreet[- ]?(level )?(image|view|photo)\b|\bphotos?\b"
                     r"|\bimages?\b|\bcamera\b|\bin the picture\b", q):
            return Intent("visual_grounded", 0.8, slots, notes, query)

        if re.search(r"\bbut (no|not|without)\b|\bwithout\b.*\bnearby\b|\bhave .* but no\b", q):
            return Intent("join_with_without", 0.85, slots, notes, query)

        if re.search(r"\bnearest\b|\bclosest\b", q):
            return Intent("nearest", 0.9, slots, notes, query)

        if re.search(r"\binside\b|\bwithin (this|the) (area|polygon|park|zone)\b|\bcontained\b", q):
            return Intent("inside_area", 0.8, slots, notes, query)


        if height and len(types) >= 2 and re.search(r"\b(but|and)\b", q):
            return Intent("multi_constraint", 0.8, slots, notes, query)
        if re.search(r"\bnear\b.*\bbut\b.*\b(far|more than|away)\b", q):
            return Intent("multi_constraint", 0.8, slots, notes, query)

        if height:
            return Intent("filter_attribute", 0.85, slots, notes, query)

        if types and (place or slots["use_selection"] or dist):
            return Intent("find_near_place", 0.85, slots, notes, query)

        if types:
            notes.append("no location constraint found -- returning region-wide results")
            return Intent("find_near_place", 0.6, slots, notes, query)

        return Intent("unknown", 0.0, slots,
                      ["no known feature type or spatial operation was recognised"], query)


@dataclass
class Step:
    tool: str
    args: Dict[str, Any]
    why: str
    result: Optional[Dict[str, Any]] = None
    ms: float = 0.0
    ok: bool = True
    error: Optional[str] = None


@dataclass
class AgentAnswer:
    query: str
    intent: str
    intent_confidence: float
    plan: List[str]
    steps: List[Step]
    entities: List[Dict[str, Any]]
    answer: str
    evidence: List[Dict[str, Any]]
    sources: List[str]
    verification: Dict[str, Any]
    map_actions: Dict[str, Any]
    elapsed_ms: float
    uncertain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query, "intent": self.intent,
            "intent_confidence": self.intent_confidence, "plan": self.plan,
            "steps": [{"tool": s.tool, "args": s.args, "why": s.why, "ok": s.ok,
                       "n": (s.result or {}).get("n"), "ms": round(s.ms, 1),
                       "error": s.error} for s in self.steps],
            "n_entities": len(self.entities),
            "entity_ids": [e.get("id") for e in self.entities[:200]],
            "answer": self.answer, "evidence": self.evidence, "sources": self.sources,
            "verification": self.verification, "map_actions": self.map_actions,
            "elapsed_ms": round(self.elapsed_ms, 1), "uncertain": self.uncertain,
        }


CANNOT_DETERMINE = "I cannot determine that from the available data."


class GeoTwinAgent:


    def __init__(self, es: EntityStore, cfg: Config,
                 florence: Optional[FlorenceUrbanPerception] = None,
                 root: Path = HERE) -> None:
        self.es = es
        self.cfg = cfg
        self.tools = GeoTools(es, cfg)
        self.parser = IntentParser(cfg)
        self.florence = florence
        self.root = root
        self.last: Optional[AgentAnswer] = None


    def _run(self, steps: List[Step], tool: str, args: Dict[str, Any],
             why: str, fn) -> Step:
        st = Step(tool=tool, args=args, why=why)
        err = validate_args(tool, args) if tool in TOOL_SCHEMAS else None
        if err:
            st.ok, st.error = False, err
            LOG.error("tool argument validation failed: %s", err)
            steps.append(st)
            return st
        t0 = time.time()
        try:
            st.result = fn()
            st.ok = bool(st.result.get("ok", True))
            st.error = st.result.get("error")
        except Exception as e:
            st.ok, st.error = False, f"{type(e).__name__}: {e}"
            LOG.exception("tool %s crashed", tool)
        st.ms = (time.time() - t0) * 1000.0
        steps.append(st)
        return st

    def _resolve_location(self, steps: List[Step], intent: Intent,
                          selection: Optional[Dict[str, Any]]) -> Optional[Tuple[float, float, str]]:

        if intent.slots.get("use_selection") and selection:
            return (float(selection["lat"]), float(selection["lon"]),
                    selection.get("label", "the selected location"))
        place = intent.slots.get("place")
        if place:
            st = self._run(steps, "search_place", {"name": place},
                           f"geocode '{place}' against the gazetteer and OSM names",
                           lambda: self.tools.search_place(place))
            if st.ok and st.result and st.result["result"]:
                r = st.result["result"]
                return (float(r["lat"]), float(r["lon"]), str(r.get("name") or place))
            return None
        if selection:
            return (float(selection["lat"]), float(selection["lon"]),
                    selection.get("label", "the selected location"))
        return None


    def ask(self, query: str, selection: Optional[Dict[str, Any]] = None) -> AgentAnswer:
        t0 = time.time()
        steps: List[Step] = []
        intent = self.parser.parse(query, has_selection=bool(selection))
        LOG.info("[agent] intent=%s conf=%.2f slots=%s", intent.name,
                 intent.confidence, intent.slots)
        handler = getattr(self, f"_h_{intent.name}", None) or self._h_unknown
        try:
            entities, answer, evidence, sources, uncertain, extra = handler(
                query, intent, steps, selection)
        except Exception as e:
            LOG.exception("handler for %s failed", intent.name)
            entities, answer = [], f"{CANNOT_DETERMINE} (internal error: {e})"
            evidence, sources, uncertain, extra = [], [], True, {}

        if self.es.meta.get("synthetic"):
            sources = [source for source in sources if source != "OpenStreetMap"]
            sources.append("synthetic_demo")

        verification = self.verify(entities, intent, steps)
        if verification["violations"]:
            answer += (f"\n\nVerification removed {len(verification['violations'])} "
                       "result(s) that failed to satisfy the stated constraint.")
            bad = {v["id"] for v in verification["violations"]}
            entities = [e for e in entities if e.get("id") not in bad]

        ans = AgentAnswer(
            query=query, intent=intent.name, intent_confidence=intent.confidence,
            plan=[f"{s.tool}({', '.join(f'{k}={v}' for k, v in s.args.items() if k != 'polygon')})"
                  for s in steps],
            steps=steps, entities=entities, answer=answer, evidence=evidence,
            sources=sorted(set(sources)), verification=verification,
            map_actions={"highlight": [e.get("id") for e in entities[:1500] if e.get("id")],
                         **extra},
            elapsed_ms=(time.time() - t0) * 1000.0, uncertain=uncertain)
        self.last = ans
        self._log_trace(ans)
        return ans


    def verify(self, entities: List[Dict[str, Any]], intent: Intent,
               steps: List[Step]) -> Dict[str, Any]:


        checks, violations = [], []
        radius_step = next((s for s in steps if s.tool == "find_within_radius" and s.ok), None)
        if radius_step:
            lat = radius_step.args["lat"]
            lon = radius_step.args["lon"]
            rad = radius_step.args["radius_m"]
            n_bad = 0
            for e in entities:
                if "_distance_m" not in e:
                    continue
                d = point_entity_distance_m(lat, lon, e)
                if d > rad + 1.0:
                    n_bad += 1
                    violations.append({"id": e.get("id"), "reason":
                                       f"recomputed distance {d:.0f} m exceeds {rad:.0f} m"})
            checks.append({"check": "all results within the requested radius",
                           "passed": n_bad == 0, "n_checked": len(entities)})
        h = intent.slots.get("height")
        if h and entities and entities[0].get("feature_type") == "building":
            op, val = h
            bad = [e for e in entities
                   if not ((e.get("height_m", 0) > val) if op == ">" else (e.get("height_m", 0) < val))]
            for e in bad:
                violations.append({"id": e.get("id"),
                                   "reason": f"height {e.get('height_m')} m fails {op} {val}"})
            checks.append({"check": f"all buildings satisfy height {op} {val} m",
                           "passed": not bad, "n_checked": len(entities)})
        ids_ok = all(self.es.get(e["id"]) is not None for e in entities if e.get("id"))
        checks.append({"check": "every returned id exists in the entity store",
                       "passed": ids_ok, "n_checked": len(entities)})
        failed_steps = [s.tool for s in steps if not s.ok]
        checks.append({"check": "all tool calls succeeded", "passed": not failed_steps,
                       "detail": failed_steps})
        return {"checks": checks, "violations": violations,
                "passed": all(c["passed"] for c in checks)}


    def _log_trace(self, ans: AgentAnswer) -> None:
        try:
            p = self.cfg.paths(self.root)["logs"] / "agent_traces.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    **ans.to_dict()}, ensure_ascii=False) + "\n")
        except Exception as e:
            LOG.warning("trace log failed: %s", e)


    def _h_unknown(self, q, intent, steps, selection):
        return ([], f"{CANNOT_DETERMINE}\n\nI could not map this question onto a "
                    "supported spatial operation. Supported: proximity, attribute "
                    "filters, nearest-neighbour, containment, density, routing, "
                    "terrain and visual-grounding queries over "
                    f"{', '.join(sorted(FEATURE_TYPES))}.",
                [], [], True, {})

    def _h_find_near_place(self, q, intent, steps, selection):
        types = intent.slots["feature_types"] or ["poi"]
        ft = types[0]
        radius = intent.slots.get("radius_m")


        if (len(types) >= 2 and not intent.slots.get("place")
                and not intent.slots.get("use_selection")):
            subject, other = types[0], types[1]
            d = radius or 500.0
            sres = self._run(steps, "find_features", {"feature_type": subject},
                             f"retrieve all {subject} features as the subject set",
                             lambda: self.tools.find_features(subject))
            pool = sres.result["result"] if sres.ok else []
            jres = self._run(steps, "spatial_join",
                             {"right_type": other, "max_distance_m": d, "mode": "any"},
                             f"keep {subject} features having a {other} within {d:.0f} m",
                             lambda: self.tools.spatial_join(pool, other, d, "any"))
            ents = jres.result["result"] if jres.ok else []
            ev = [{"id": e["id"], "name": e.get("name"),
                   "distance_m": e.get("_join_min_m"), "n_matched": e.get("_join_n"),
                   "constraint": f"{other} within {d:.0f} m",
                   "source": e["provenance"]["data_source"]} for e in ents[:12]]
            txt = (f"**{len(ents)} of {len(pool)} {subject} features** have at least one "
                   f"{other} within {d:.0f} m. Distances are measured between feature "
                   "geometries, not centroids.")
            return (ents, txt, ev, ["OpenStreetMap"], not ents, {})

        loc = self._resolve_location(steps, intent, selection)
        if loc is None:
            if intent.slots.get("place"):
                return ([], f"{CANNOT_DETERMINE}\n\nI could not geocode "
                            f"'{intent.slots['place']}'. Add it to config.yaml:gazetteer "
                            "or click the location on the map and ask again.",
                        [], [], True, {})
            res = self._run(steps, "find_features", {"feature_type": ft},
                            f"no location constraint -- list all {ft} in the region",
                            lambda: self.tools.find_features(ft))
            ents = res.result["result"] if res.ok else []
            return (ents, f"Found {len(ents)} {ft} features across the active region "
                          f"({self.es.meta.get('region_label')}).",
                    [], ["OpenStreetMap"], False, {})
        lat, lon, label = loc
        radius = radius or 1000.0
        self._run(steps, "buffer", {"lat": lat, "lon": lon, "radius_m": radius},
                  f"create a {radius:.0f} m search buffer around {label}",
                  lambda: self.tools.buffer(lat, lon, radius))
        res = self._run(steps, "find_within_radius",
                        {"feature_type": ft, "lat": lat, "lon": lon, "radius_m": radius},
                        f"select {ft} features whose geometry falls inside the buffer",
                        lambda: self.tools.find_within_radius(ft, lat, lon, radius))
        ents = res.result["result"] if res.ok else []
        h = intent.slots.get("height")
        if h and ft == "building":
            op, val = h
            fres = self._run(steps, "filter_by_attribute",
                             {"field": "height_m", "op": op, "value": val},
                             f"keep buildings with modelled height {op} {val} m",
                             lambda: self.tools.filter_by_attribute(ents, "height_m", op, val))
            ents = fres.result["result"] if fres.ok else []
        ev = [{"id": e["id"], "name": e.get("name"), "distance_m": e.get("_distance_m"),
               "constraint": f"within {radius:.0f} m of {label}",
               "source": e["provenance"]["data_source"]} for e in ents[:12]]
        if not ents:
            txt = (f"No {ft} features are mapped within {radius:.0f} m of {label} "
                   f"in the active region. This means none exist in the cached "
                   f"OpenStreetMap extract -- not necessarily that none exist on the ground.")
            return (ents, txt, ev, ["OpenStreetMap"], True, {})
        near, far = ents[0], ents[-1]
        txt = (f"Found **{len(ents)} {ft}** within {radius:.0f} m of {label}. "
               f"The closest is {near.get('name') or near['id']} at "
               f"{near['_distance_m']:.0f} m; the farthest within the buffer is "
               f"{far.get('name') or far['id']} at {far['_distance_m']:.0f} m.")
        if h and ft == "building":
            txt += (f" All returned buildings have a modelled height {h[0]} {h[1]:.0f} m; "
                    "see the provenance panel for how many of those heights are "
                    "OSM-observed rather than estimated.")
        return (ents, txt, ev, ["OpenStreetMap"], False, {})

    def _h_filter_attribute(self, q, intent, steps, selection):
        ft = (intent.slots["feature_types"] or ["building"])[0]
        if ft != "building":
            ft = "building"
        op, val = intent.slots["height"]
        loc = self._resolve_location(steps, intent, selection)
        if loc:
            lat, lon, label = loc
            radius = intent.slots.get("radius_m") or 500.0
            res = self._run(steps, "find_within_radius",
                            {"feature_type": "building", "lat": lat, "lon": lon,
                             "radius_m": radius},
                            f"restrict buildings to {radius:.0f} m around {label}",
                            lambda: self.tools.find_within_radius("building", lat, lon, radius))
            pool = res.result["result"] if res.ok else []
            scope = f"within {radius:.0f} m of {label}"
        else:
            res = self._run(steps, "find_features", {"feature_type": "building"},
                            "retrieve all buildings in the region",
                            lambda: self.tools.find_features("building"))
            pool = res.result["result"] if res.ok else []
            scope = "across the active region"
        fres = self._run(steps, "filter_by_attribute",
                         {"field": "height_m", "op": op, "value": val},
                         f"keep buildings whose modelled height is {op} {val} m",
                         lambda: self.tools.filter_by_attribute(pool, "height_m", op, val))
        ents = fres.result["result"] if fres.ok else []
        ents = sorted(ents, key=lambda e: -e.get("height_m", 0))
        obs = sum(1 for e in ents if e.get("height_source") == "observed_osm")
        ev = [{"id": e["id"], "name": e.get("name"), "height_m": e["height_m"],
               "height_source": e["height_source"],
               "constraint": f"height {op} {val} m",
               "source": e["provenance"]["data_source"]} for e in ents[:12]]
        if not ents:
            return (ents, f"No buildings {scope} have a modelled height {op} {val} m.",
                    ev, ["OpenStreetMap"], True, {})
        txt = (f"**{len(ents)} buildings** {scope} have a modelled height {op} {val} m "
               f"(tallest: {ents[0]['height_m']:.0f} m). "
               f"Important caveat: only **{obs} of {len(ents)}** of these heights are "
               f"OSM-observed; the rest are inferred from storey counts or are typed "
               f"default estimates, so this is a modelled answer, not a measured one.")
        return (ents, txt, ev, ["OpenStreetMap", "GeoTwin height model"], obs == 0, {})

    def _h_nearest(self, q, intent, steps, selection):
        ft = (intent.slots["feature_types"] or ["poi"])[0]
        loc = self._resolve_location(steps, intent, selection)
        if loc is None:
            return ([], f"{CANNOT_DETERMINE}\n\nTell me a place name, or click a "
                        "location on the map, so I know what to measure from.",
                    [], [], True, {})
        lat, lon, label = loc
        k = 5 if re.search(r"\b(list|top|few|several)\b", q.lower()) else 1
        res = self._run(steps, "find_nearest",
                        {"feature_type": ft, "lat": lat, "lon": lon, "k": k},
                        f"expanding-ring nearest-neighbour search for {ft}",
                        lambda: self.tools.find_nearest(ft, lat, lon, k))
        ents = res.result["result"] if res.ok else []
        if not ents:
            return ([], f"{CANNOT_DETERMINE}\n\n{res.error}", [], ["OpenStreetMap"], True, {})
        e = ents[0]
        ev = [{"id": x["id"], "name": x.get("name"), "distance_m": x["_distance_m"],
               "constraint": "nearest by straight-line distance",
               "source": x["provenance"]["data_source"]} for x in ents]
        txt = (f"The nearest {ft} to {label} is **{e.get('name') or e['id']}**, "
               f"{e['_distance_m']:.0f} m away in a straight line. "
               "Straight-line distance is not travel distance -- ask for a route if "
               "you need the walking or driving path.")
        return (ents, txt, ev, ["OpenStreetMap", "haversine"], False, {})

    def _h_inside_area(self, q, intent, steps, selection):
        types = intent.slots["feature_types"] or ["building"]
        target = next((t for t in types if t in ("park", "water")), None)
        inner = next((t for t in types if t not in ("park", "water")), "building")
        area = None

        if selection and selection.get("entity_id"):
            cand = self.es.get(selection["entity_id"])
            if cand and cand.get("polygon"):
                area = cand


        if area is None and intent.slots.get("place"):
            st = self._run(steps, "search_place", {"name": intent.slots["place"]},
                           f"resolve the named area '{intent.slots['place']}'",
                           lambda: self.tools.search_place(intent.slots["place"]))
            if st.ok and st.result["result"] and st.result["result"].get("entity_id"):
                cand = self.es.get(st.result["result"]["entity_id"])
                if cand and cand.get("polygon"):
                    area = cand
        if area is None and target:
            res = self._run(steps, "find_features", {"feature_type": target},
                            f"retrieve candidate {target} polygons",
                            lambda: self.tools.find_features(target))
            cands = [c for c in (res.result["result"] if res.ok else []) if c.get("polygon")]
            loc = self._resolve_location(steps, intent, selection)
            if loc:
                lat, lon, _ = loc
                cands.sort(key=lambda r: point_entity_distance_m(lat, lon, r))
                area = cands[0] if cands else None
            elif len(cands) == 1:
                area = cands[0]
        if area is None or not area.get("polygon"):
            n = len(self.es.select(target)) if target else 0
            return ([], f"{CANNOT_DETERMINE}\n\nI need one specific areal feature to "
                        f"test containment against, and the question does not identify "
                        f"one ({n} candidate {target or 'area'} polygons exist in this "
                        "region). Click the area on the map, or name it exactly.",
                    [], [], True, {})
        pres = self._run(steps, "find_features", {"feature_type": inner},
                         f"retrieve all {inner} features as the containment candidates",
                         lambda: self.tools.find_features(inner))
        pool = pres.result["result"] if pres.ok else []
        res = self._run(steps, "spatial_intersection", {"polygon": area["polygon"]},
                        f"point-in-polygon test of {inner} centroids against "
                        f"{area.get('name') or area['id']}",
                        lambda: self.tools.spatial_intersection(pool, area["polygon"]))
        ents = res.result["result"] if res.ok else []
        ev = [{"id": e["id"], "name": e.get("name"),
               "constraint": f"centroid inside {area['id']}",
               "source": e["provenance"]["data_source"]} for e in ents[:12]]
        txt = (f"**{len(ents)} {inner} features** have their centroid inside "
               f"{area.get('name') or area['id']}. Containment is tested on centroids, "
               "so features straddling the boundary are counted by their centre point.")
        return (ents, txt, ev, ["OpenStreetMap", "point-in-polygon"], False,
                {"polygon": area["polygon"]})

    def _h_multi_constraint(self, q, intent, steps, selection):

        h = intent.slots.get("height") or (">", 20.0)
        near_t = next((t for t in intent.slots["feature_types"]
                       if t in ("park", "water", "vegetation", "school", "hospital")), "park")
        far_t = next((t for t in intent.slots["feature_types"]
                      if t in ("major_road", "road")), "major_road")
        dists = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b",
                                              q.lower())]
        near_d = dists[1] if len(dists) > 1 else 300.0
        far_d = dists[2] if len(dists) > 2 else 300.0
        res = self._run(steps, "find_features", {"feature_type": "building"},
                        "retrieve all buildings as the candidate pool",
                        lambda: self.tools.find_features("building"))
        pool = res.result["result"] if res.ok else []
        f1 = self._run(steps, "filter_by_attribute",
                       {"field": "height_m", "op": h[0], "value": h[1]},
                       f"apply the height constraint ({h[0]} {h[1]} m)",
                       lambda: self.tools.filter_by_attribute(pool, "height_m", h[0], h[1]))
        tall = f1.result["result"] if f1.ok else []
        j1 = self._run(steps, "spatial_join",
                       {"right_type": near_t, "max_distance_m": near_d, "mode": "any"},
                       f"keep buildings with a {near_t} within {near_d:.0f} m",
                       lambda: self.tools.spatial_join(tall, near_t, near_d, "any"))
        near_ok = j1.result["result"] if j1.ok else []
        j2 = self._run(steps, "spatial_join",
                       {"right_type": far_t, "max_distance_m": far_d, "mode": "none"},
                       f"drop buildings that have a {far_t} within {far_d:.0f} m",
                       lambda: self.tools.spatial_join(near_ok, far_t, far_d, "none"))
        ents = j2.result["result"] if j2.ok else []
        ents = sorted(ents, key=lambda e: -e.get("height_m", 0))
        ev = [{"id": e["id"], "name": e.get("name"), "height_m": e.get("height_m"),
               "height_source": e.get("height_source"),
               "constraint": f"height {h[0]} {h[1]} m AND {near_t} within {near_d:.0f} m "
                             f"AND no {far_t} within {far_d:.0f} m",
               "source": e["provenance"]["data_source"]} for e in ents[:12]]
        txt = (f"**{len(ents)} buildings** satisfy all three constraints: "
               f"modelled height {h[0]} {h[1]:.0f} m, at least one {near_t} within "
               f"{near_d:.0f} m, and no {far_t} within {far_d:.0f} m. "
               f"The funnel was {len(pool)} buildings → {len(tall)} tall → "
               f"{len(near_ok)} near a {near_t} → {len(ents)} also far from a {far_t}.")
        return (ents, txt, ev, ["OpenStreetMap", "GeoTwin height model"], not ents, {})

    def _h_join_with_without(self, q, intent, steps, selection):

        types = intent.slots["feature_types"]
        base = "road"
        with_t = next((t for t in types if t in ("tree", "vegetation")), "vegetation")
        without_t = next((t for t in types if t in ("crossing", "bus_stop")), "crossing")
        d = intent.slots.get("radius_m") or 50.0
        d2 = 100.0
        res = self._run(steps, "find_features", {"feature_type": base},
                        "retrieve the road network as the candidate pool",
                        lambda: self.tools.find_features(base))
        pool = res.result["result"] if res.ok else []
        j1 = self._run(steps, "spatial_join",
                       {"right_type": with_t, "max_distance_m": d, "mode": "any"},
                       f"keep roads with {with_t} within {d:.0f} m",
                       lambda: self.tools.spatial_join(pool, with_t, d, "any"))
        got = j1.result["result"] if j1.ok else []
        j2 = self._run(steps, "spatial_join",
                       {"right_type": without_t, "max_distance_m": d2, "mode": "none"},
                       f"drop roads that have a {without_t} within {d2:.0f} m",
                       lambda: self.tools.spatial_join(got, without_t, d2, "none"))
        ents = j2.result["result"] if j2.ok else []
        n_without = len(self.es.select(without_t))
        ev = [{"id": e["id"], "name": e.get("name"),
               "n_matched": e.get("_join_n"),
               "constraint": f"{with_t} within {d:.0f} m AND no {without_t} within {d2:.0f} m",
               "source": e["provenance"]["data_source"]} for e in ents[:12]]
        txt = (f"**{len(ents)} roads** have {with_t} within {d:.0f} m but no mapped "
               f"{without_t} within {d2:.0f} m ({len(pool)} roads → {len(got)} with "
               f"{with_t} → {len(ents)} also without a {without_t}).")
        unc = n_without < 20
        if unc:
            txt += (f"\n\n⚠️ Only {n_without} {without_t} features are mapped in this "
                    "region at all. Absence in OpenStreetMap is weak evidence of "
                    "absence on the ground, so treat this result as a mapping-coverage "
                    "indication rather than a confirmed infrastructure gap.")
        return (ents, txt, ev, ["OpenStreetMap"], unc, {})

    def _h_density(self, q, intent, steps, selection):
        cell = 250.0
        res = self._run(steps, "calculate_building_density",
                        {"cell_m": cell, "top_k": 25},
                        f"count building centroids on a {cell:.0f} m grid",
                        lambda: self.tools.calculate_building_density(cell, 25))
        cells = res.result["result"] if res.ok else []
        if not cells:
            return ([], f"{CANNOT_DETERMINE}\n\nNo buildings are loaded.", [], [], True, {})
        top = cells[0]
        ev = [{"id": c["id"], "count": c["count"], "density_per_ha": c["density_per_ha"],
               "constraint": f"{cell:.0f} m grid cell", "source": "OpenStreetMap"}
              for c in cells[:10]]
        txt = (f"The highest building density is **{top['density_per_ha']} buildings/ha** "
               f"({top['count']} footprints in one {cell:.0f} m cell). "
               f"The {len(cells)} densest cells are highlighted. Density is computed "
               "from OSM footprint centroids, so it reflects mapping completeness as "
               "well as real built form.")
        return (cells, txt, ev, ["OpenStreetMap footprints"], False,
                {"density_cells": cells})

    def _h_route(self, q, intent, steps, selection):
        fp_ = intent.slots.get("from_place")
        tp = intent.slots.get("to_place")
        mode = intent.slots.get("mode", "walk")
        avoid = intent.slots.get("avoid", [])
        src = dst = None
        if fp_:
            st = self._run(steps, "search_place", {"name": fp_}, f"geocode origin '{fp_}'",
                           lambda: self.tools.search_place(fp_))
            if st.ok and st.result["result"]:
                r = st.result["result"]
                src = (r["lat"], r["lon"], r.get("name") or fp_)
        if tp:
            if re.search(r"\bthis\b|\bselected\b|\bhere\b", tp.lower()) and selection:
                dst = (selection["lat"], selection["lon"],
                       selection.get("label", "the selected location"))
            else:
                st = self._run(steps, "search_place", {"name": tp},
                               f"geocode destination '{tp}'",
                               lambda: self.tools.search_place(tp))
                if st.ok and st.result["result"]:
                    r = st.result["result"]
                    dst = (r["lat"], r["lon"], r.get("name") or tp)
        if src is None and selection:
            src = (selection["lat"], selection["lon"], "the selected location")
        if src is None or dst is None:
            return ([], f"{CANNOT_DETERMINE}\n\nI need both an origin and a destination. "
                        f"Origin resolved: {bool(src)}; destination resolved: {bool(dst)}. "
                        "Name places from the gazetteer, or click one on the map.",
                    [], [], True, {})
        res = self._run(steps, "route",
                        {"from_lat": src[0], "from_lon": src[1],
                         "to_lat": dst[0], "to_lon": dst[1], "mode": mode, "avoid": avoid},
                        f"Dijkstra shortest path on the {mode} network"
                        + (f", excluding {avoid} roads" if avoid else ""),
                        lambda: route_tool(self.tools, src[0], src[1], dst[0], dst[1],
                                           mode, avoid))
        if not res.ok:
            return ([], f"{CANNOT_DETERMINE}\n\n{res.error}", [], ["OpenStreetMap"], True, {})
        r = res.result["result"]
        ev = [{"id": "ROUTE", "distance_m": r["total_length_m"],
               "constraint": f"{mode} network"
                             + (f", avoiding {', '.join(avoid)} roads" if avoid else ""),
               "roads_used": r["roads_used"][:8], "source": "OpenStreetMap road geometry"}]
        txt = (f"The shortest {mode} route from {src[2]} to {dst[2]} is "
               f"**{r['total_length_m']/1000:.2f} km** (~{r['estimated_minutes']:.0f} min "
               f"at {'4.9' if mode == 'walk' else '30'} km/h), over {r['n_segments']} "
               f"road segments.")
        if r["roads_used"]:
            txt += f" Named roads used: {', '.join(r['roads_used'][:6])}."
        if avoid:
            txt += f" {', '.join(avoid)}-class roads were excluded from the graph."
        txt += (f" Endpoints were snapped {r['snap_from_m']:.0f} m and "
                f"{r['snap_to_m']:.0f} m onto the network.")
        if mode == "walk":
            txt += (" This uses road segments that permit pedestrians; it is not an "
                    "accessibility assessment, since kerb, ramp and surface data are "
                    "not available for this area.")
        return ([], txt, ev, ["OpenStreetMap road geometry", "Dijkstra"], False,
                {"route": r})

    def _h_describe_location(self, q, intent, steps, selection):
        loc = self._resolve_location(steps, intent, selection)
        if loc is None:
            return ([], f"{CANNOT_DETERMINE}\n\nClick a point on the map (or name a "
                        "place) and ask again.", [], [], True, {})
        lat, lon, label = loc
        radius = intent.slots.get("radius_m") or 300.0
        res = self._run(steps, "describe_location",
                        {"lat": lat, "lon": lon, "radius_m": radius},
                        f"summarise all mapped features within {radius:.0f} m",
                        lambda: self.tools.describe_location(lat, lon, radius))
        d = res.result["result"] if res.ok else {}
        bits = []
        for ft in ("building", "road", "park", "vegetation", "water", "hospital", "school"):
            c = (d.get(ft) or {}).get("count", 0)
            if c:
                bits.append(f"{c} {ft}{'s' if c != 1 else ''}")
        road = d.get("nearest_named_road")
        nh = d.get("nearest_hospital_any_distance")
        txt = (f"**According to the map**, within {radius:.0f} m of {label} there "
               f"{'is' if len(bits) == 1 else 'are'} {', '.join(bits) if bits else 'no mapped features'}.")
        if road:
            txt += f" The nearest named road is {road['name']}, about {road['distance_m']:.0f} m away."
        if nh:
            txt += f" The nearest mapped hospital is {nh['name'] or nh['id']} at {nh['distance_m']:.0f} m."

        obs = [o for o in self.es.tables.get("observations", [])
               if haversine_m(lat, lon, o["centroid"][1], o["centroid"][0]) <= radius]
        sources = ["OpenStreetMap"]
        if obs:
            counts: Dict[str, int] = {}
            for o in obs:
                counts[o["object_type"]] = counts.get(o["object_type"], 0) + 1
            top = ", ".join(f"{v}× {k}" for k, v in
                            sorted(counts.items(), key=lambda kv: -kv[1])[:6])
            txt = (f"**Florence-2 detects** {top} in street-level imagery near this "
                   f"point. " + txt)
            sources.append("Florence-2 visual observations (user imagery)")
        else:
            txt += ("\n\nNo Florence-2 visual observations are grounded within this "
                    "radius, so this description is from map data only.")
        ents = [self.es.get(v["id"]) for k in ("building", "road", "park")
                for v in [(d.get(k) or {}).get("nearest")] if v and self.es.get(v["id"])]
        ev = [{"id": k, "nearest": (d.get(k) or {}).get("nearest"),
               "count": (d.get(k) or {}).get("count"),
               "constraint": f"within {radius:.0f} m", "source": "OpenStreetMap"}
              for k in ("building", "road", "park", "hospital")]
        return ([e for e in ents if e], txt, ev, sources, False,
                {"marker": {"lat": lat, "lon": lon, "label": label}})

    def _h_visual_grounded(self, q, intent, steps, selection):

        obs = self.es.tables.get("observations", [])
        loc = self._resolve_location(steps, intent, selection)
        radius = intent.slots.get("radius_m") or 200.0
        target = next((t for t in intent.slots["feature_types"]
                       if t in ("tree", "vegetation")), "tree")
        if not obs:
            fl = self.florence.status() if self.florence else {"path_exists": False}
            return ([], f"{CANNOT_DETERMINE}\n\nNo Florence-2 visual observations have "
                        "been ingested, so I cannot say what is *visible* here -- only "
                        "what is *mapped*. Run:\n\n"
                        "`python -m geotwin_agent ingest-images --dir ./images`\n\n"
                        f"Florence-2 model present on this machine: {fl.get('path_exists')}.",
                    [], [], True, {})
        if loc is None:
            sel = obs
            label = "the whole region"
        else:
            lat, lon, label = loc
            sel = [o for o in obs
                   if haversine_m(lat, lon, o["centroid"][1], o["centroid"][0]) <= radius]
        want = {"tree": {"tree", "trees", "vegetation", "plant", "bush"},
                "vegetation": {"tree", "trees", "vegetation", "grass", "plant", "bush"}}[target]
        hits = [o for o in sel if str(o.get("object_type", "")).lower() in want]
        mapped = (self.tools.find_within_radius(target, loc[0], loc[1], radius)["result"]
                  if loc else self.es.select(target))
        ev = [{"id": o["id"], "object_type": o["object_type"],
               "image_id": o["image_id"], "confidence": o.get("confidence"),
               "near_road": (o["context"].get("near_road") or {}).get("name"),
               "distance_to_road_m": (o["context"].get("near_road") or {}).get("distance_m"),
               "constraint": f"detected in imagery within {radius:.0f} m of {label}",
               "source": "florence2_observation"} for o in hits[:12]]
        if not hits:
            txt = (f"**Florence-2** detected no {target} in the {len(sel)} grounded "
                   f"observation(s) near {label}. **The map** records "
                   f"{len(mapped)} mapped {target} feature(s) there. "
                   "Visual absence in a small image sample is weak evidence.")
            return ([], txt, ev, ["Florence-2 visual observations", "OpenStreetMap"],
                    True, {})
        imgs = sorted({o["image_id"] for o in hits})
        roads = sorted({(o["context"].get("near_road") or {}).get("name")
                        for o in hits} - {None})
        txt = (f"**Florence-2 detects** {len(hits)} {target} instance(s) across "
               f"{len(imgs)} image(s) near {label}. "
               f"**According to the map**, those observations sit closest to "
               f"{', '.join(roads[:4]) if roads else 'no named road'}, and "
               f"{len(mapped)} {target} feature(s) are independently mapped in "
               "OpenStreetMap there. The visual and map evidence are reported "
               "separately and were produced by different systems.")
        return ([], txt, ev, ["Florence-2 visual observations", "OpenStreetMap"], False,
                {"observations": [o["id"] for o in hits]})

    def _h_terrain_access(self, q, intent, steps, selection):
        loc = self._resolve_location(steps, intent, selection)
        if loc is None:
            return ([], f"{CANNOT_DETERMINE}\n\nName or click the location whose "
                        "access roads you want assessed.", [], [], True, {})
        lat, lon, label = loc
        radius = intent.slots.get("radius_m") or 800.0
        res = self._run(steps, "terrain_susceptibility",
                        {"lat": lat, "lon": lon, "radius_m": radius},
                        "sample SRTM elevation along nearby roads and rank them by "
                        "relative height",
                        lambda: terrain_susceptibility(self.tools, lat, lon, radius,
                                                       self.cfg, self.root))
        if not res.ok:
            return ([], f"{CANNOT_DETERMINE}\n\n{res.error}\n\nI will not infer flood "
                        "risk from map geometry alone.", [], [], True, {})
        rows = res.result["result"]
        low = [r for r in rows if r["relative_percentile"] <= 20]
        ev = [{"id": r["id"], "name": r.get("name"), "elevation_m": r["elevation_m"],
               "relative_percentile": r["relative_percentile"],
               "constraint": "lowest quintile of sampled local elevation",
               "source": res.result["provenance"]["sources"][0]} for r in low[:12]]
        txt = (f"Of {len(rows)} roads sampled within {radius:.0f} m of {label}, "
               f"**{len(low)} sit in the lowest quintile of local elevation** "
               f"({rows[0]['elevation_m']:.0f}–{rows[-1]['elevation_m']:.0f} m a.s.l. "
               "across the sample).\n\n"
               "⚠️ **This is terrain susceptibility, not a flood model.** Low-lying "
               "terrain is a susceptibility indicator only. Without a hydrological "
               "model or an observed flood extent for Islamabad, I cannot say these "
               "roads would actually be inundated, or that access would fail.")
        ents = [self.es.get(r["id"]) for r in low if self.es.get(r["id"])]
        return (ents, txt, ev, res.result["provenance"]["sources"], True, {})

    def _h_explain_previous(self, q, intent, steps, selection):
        if not self.last:
            return ([], "There is no previous result to explain yet. Ask a spatial "
                        "question first.", [], [], True, {})
        p = self.last
        lines = [f"**Why I returned that answer to “{p.query}”**", "",
                 f"Interpreted intent: `{p.intent}` (confidence {p.intent_confidence:.2f}).",
                 "", "Operations executed, in order:"]
        for i, s in enumerate(p.steps, 1):
            n = (s.result or {}).get("n")
            lines.append(f"{i}. `{s.tool}` — {s.why}"
                         + (f" → {n} result(s)" if n is not None else "")
                         + ("" if s.ok else f" → FAILED: {s.error}"))
        lines += ["", "Verification:"]
        for c in p.verification["checks"]:
            lines.append(f"- {'✅' if c['passed'] else '❌'} {c['check']}"
                         + (f" (n={c['n_checked']})" if "n_checked" in c else ""))
        if p.evidence:
            lines += ["", "Evidence for the top results:"]
            for e in p.evidence[:6]:
                bits = [f"`{e.get('id')}`"]
                if e.get("name"):
                    bits.append(str(e["name"]))
                if e.get("distance_m") is not None:
                    bits.append(f"{e['distance_m']:.0f} m")
                if e.get("constraint"):
                    bits.append(f"satisfies: {e['constraint']}")
                bits.append(f"source: {e.get('source')}")
                lines.append("- " + " · ".join(bits))
        lines += ["", f"Data sources: {', '.join(p.sources) or 'none'}.",
                  f"Total execution time: {p.elapsed_ms:.0f} ms."]
        return ([], "\n".join(lines), p.evidence, p.sources, p.uncertain, {})


class LocalLLMExplainer:


    def __init__(self, model_path: str, device: str = "cuda:0",
                 allow_cpu_fallback: bool = True) -> None:
        self.model_path = model_path
        self.device = device
        self.allow_cpu_fallback = allow_cpu_fallback
        self._tok = None
        self._model = None
        self.error: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self.model_path) and Path(self.model_path).exists()

    def load(self) -> bool:
        if self._model is not None:
            return True
        if not self.available:
            self.error = f"LLM path not found: {self.model_path}"
            return False
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.device, note = resolve_device(self.device, self.allow_cpu_fallback)
            LOG.info("LLM explainer device: %s (%s)", self.device, note)
            self._tok = AutoTokenizer.from_pretrained(
                self.model_path, local_files_only=True, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, local_files_only=True, trust_remote_code=True,
                torch_dtype=(torch.float16 if self.device.startswith("cuda")
                             else torch.float32)
            ).to(self.device).eval()
            return True
        except Exception as e:
            self.error = f"LLM load failed: {e}"
            LOG.warning(self.error)
            return False

    def rewrite(self, ans: AgentAnswer) -> Optional[str]:
        if not self.load():
            return None
        facts = json.dumps({"answer": ans.answer, "evidence": ans.evidence[:10],
                            "sources": ans.sources}, ensure_ascii=False)[:3500]
        prompt = ("You rewrite a geospatial result more fluently. Use ONLY the facts "
                  "given. Do not add any number, place or claim that is not present. "
                  "Keep every distance and count exactly as given.\n\n"
                  f"FACTS:\n{facts}\n\nRewritten answer:")
        try:
            import torch
            ids = self._tok(prompt, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out = self._model.generate(**ids, max_new_tokens=300, do_sample=False)
            text = self._tok.decode(out[0][ids["input_ids"].shape[1]:],
                                    skip_special_tokens=True).strip()
        except Exception as e:
            LOG.warning("LLM rewrite failed: %s", e)
            return None

        allowed = set(re.findall(r"\d+(?:\.\d+)?", facts))
        produced = set(re.findall(r"\d+(?:\.\d+)?", text))
        if not produced <= allowed:
            LOG.warning("LLM rewrite rejected: introduced numbers %s",
                        sorted(produced - allowed)[:6])
            return None
        return text


__all__ = [name for name in globals() if not name.startswith("__")]
