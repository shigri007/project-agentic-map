from __future__ import annotations

from .data import *

PROVENANCE_COLORS = {
    "observed_osm": [46, 160, 67, 220],
    "inferred_levels": [230, 160, 30, 210],
    "default_estimate": [150, 150, 155, 170],
}

USE_COLORS = {
    "residential": [140, 160, 190, 205], "apartments": [110, 140, 200, 215],
    "house": [160, 175, 195, 200], "commercial": [225, 140, 70, 215],
    "retail": [235, 175, 80, 215], "office": [90, 130, 215, 220],
    "school": [120, 200, 130, 215], "hospital": [225, 90, 90, 225],
    "industrial": [150, 120, 170, 210], "mosque": [90, 190, 180, 220],
}

ROAD_COLORS = {
    "major": [230, 120, 60, 230], "minor": [130, 130, 140, 190],
    "pedestrian": [70, 180, 120, 200], "other": [160, 160, 165, 150],
}
ROAD_WIDTH = {"major": 7.0, "minor": 3.0, "pedestrian": 2.0, "other": 2.0}

POI_COLORS = {
    "healthcare": [220, 50, 60, 235],
    "education": [50, 130, 220, 235],
    "poi": [120, 120, 130, 200],
}


def height_ramp(h: float, hmax: float = 60.0) -> List[int]:

    t = max(0.0, min(1.0, h / max(1.0, hmax)))
    if t < 0.5:
        u = t / 0.5
        return [int(60 + 180 * u), int(110 + 130 * u), int(220 - 60 * u), 215]
    u = (t - 0.5) / 0.5
    return [int(240), int(240 - 170 * u), int(160 - 130 * u), 225]


def _esc(v: Any) -> str:
    if v is None:
        return "&mdash;"
    return (str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


_SRC_SHORT = {"observed_osm": "measured", "inferred_levels": "from levels",
              "default_estimate": "estimated"}


def _building_tooltip(r: Dict[str, Any]) -> str:
    return (f"<b>{_esc(r.get('name') or r['building_type'])}</b><br/>"
            f"{r['height_m']:.0f} m ({_SRC_SHORT[r['height_source']]})<br/>"
            f"<i>click for full record</i>")


def _rc(coords: Sequence[Sequence[float]], nd: int = 5) -> List[List[float]]:


    return [[round(float(x), nd), round(float(y), nd)] for x, y in coords]


def viewport_radius_m(zoom: float) -> float:


    return max(400.0, min(30000.0, 4.0e7 / (2.0 ** float(zoom))))


def build_render_payload(store: Dict[str, Any], cfg: Config,
                         height_filter: Tuple[float, float] = (0.0, 1e9),
                         colour_mode: str = "height",
                         show: Optional[set] = None,
                         poi_subcats: Optional[set] = None,
                         road_classes: Optional[set] = None,
                         selected_id: Optional[str] = None,
                         center: Optional[Tuple[float, float]] = None,
                         radius_m: Optional[float] = None,
                         budget: Optional[int] = None) -> Dict[str, List[Dict[str, Any]]]:


    show = show if show is not None else {"buildings", "roads", "hospitals", "schools",
                                          "parks", "water", "vegetation", "pois"}
    out: Dict[str, List[Dict[str, Any]]] = {
        "buildings": [], "roads": [], "parks": [], "water": [], "water_lines": [],
        "vegetation": [], "pois": [], "selected": []
    }
    lo, hi = height_filter


    if center is not None and radius_m:
        c_lat, c_lon = center
        kx = math.cos(math.radians(c_lat)) or 1e-6
        r_deg2 = (radius_m / 110540.0) ** 2

        def visible(lon: float, lat: float) -> bool:
            dy = lat - c_lat
            dx = (lon - c_lon) * kx
            return (dx * dx + dy * dy) <= r_deg2
    else:
        def visible(lon: float, lat: float) -> bool:
            return True

    if "buildings" in show:
        hmax = max([r["height_m"] for r in store.get("buildings", [])] or [60.0])
        cap = min(budget or cfg.max_buildings_render, cfg.max_buildings_render)
        for r in store.get("buildings", []):
            if len(out["buildings"]) >= cap:
                break
            h = r["height_m"]
            if not (lo <= h <= hi):
                continue
            if not visible(r["centroid"][0], r["centroid"][1]):
                continue
            if colour_mode == "provenance":
                col = PROVENANCE_COLORS[r["height_source"]]
            elif colour_mode == "use":
                col = USE_COLORS.get(str(r["building_type"]), [150, 155, 165, 205])
            else:
                col = height_ramp(h, hmax)


            rec = {
                "id": r["id"], "polygon": _rc(r["polygon"]), "elevation": h,
                "color": col, "tt": _building_tooltip(r),
            }
            if selected_id and r["id"] == selected_id:
                rec["color"] = [255, 0, 200, 255]
                out["selected"].append(rec)
            out["buildings"].append(rec)

    if "roads" in show:
        rc = road_classes or {"major", "minor", "pedestrian", "other"}
        for r in store.get("roads", []):
            if len(out["roads"]) >= cfg.max_roads_render:
                break
            if r["road_class"] not in rc:
                continue
            if not visible(r["centroid"][0], r["centroid"][1]):
                continue
            out["roads"].append({
                "id": r["id"], "path": _rc(r["path"]),
                "color": ROAD_COLORS[r["road_class"]],
                "width": ROAD_WIDTH[r["road_class"]],
                "tt": (f"<b>{_esc(r.get('name') or r['road_type'])}</b><br/>"
                       f"{_esc(r['road_class'])} &middot; {r['length_m']:.0f} m<br/>"
                       f"<i>click for full record</i>"),
            })

    if "parks" in show:
        for r in store.get("parks", []):
            if not visible(r["centroid"][0], r["centroid"][1]):
                continue
            if r.get("polygon"):
                out["parks"].append({
                    "id": r["id"], "polygon": r["polygon"], "color": [70, 170, 90, 130],
                    "tt": (f"<b>{_esc(r.get('name') or 'Park')}</b><br/>id: {_esc(r['id'])}<br/>"
                           f"kind: {_esc(r['subcategory'])}<br/>area: {_esc(r['area_m2'])} m&sup2;<br/>"
                           f"source: {_esc(r['provenance']['data_source'])}"),
                })

    if "vegetation" in show:
        for r in store.get("vegetation", []):
            if not visible(r["centroid"][0], r["centroid"][1]):
                continue
            if r.get("polygon"):
                out["vegetation"].append({
                    "id": r["id"], "polygon": r["polygon"], "color": [110, 190, 120, 110],
                    "tt": (f"<b>Vegetation</b><br/>id: {_esc(r['id'])}<br/>"
                           f"kind: {_esc(r['subcategory'])}<br/>"
                           f"confidence: {r['confidence']} (OSM-mapped, not detected)<br/>"
                           f"source: {_esc(r['provenance']['data_source'])}"),
                })

    if "water" in show:
        for r in store.get("water", []):
            if not visible(r["centroid"][0], r["centroid"][1]):
                continue
            tt = (f"<b>{_esc(r.get('name') or 'Water')}</b><br/>id: {_esc(r['id'])}<br/>"
                  f"kind: {_esc(r['subcategory'])}<br/>"
                  f"source: {_esc(r['provenance']['data_source'])}")
            if r.get("polygon"):
                out["water"].append({"id": r["id"], "polygon": r["polygon"],
                                     "color": [70, 130, 210, 170], "tt": tt})
            elif r.get("path"):
                out["water_lines"].append({"id": r["id"], "path": r["path"],
                                           "color": [70, 130, 210, 200], "width": 3.0, "tt": tt})

    want_cats = set()
    if "hospitals" in show:
        want_cats.add("healthcare")
    if "schools" in show:
        want_cats.add("education")
    if "pois" in show:
        want_cats.add("poi")
    for r in store.get("pois", []):
        if r["category"] not in want_cats:
            continue
        if poi_subcats and r["category"] == "poi" and r["subcategory"] not in poi_subcats:
            continue
        if not visible(r["centroid"][0], r["centroid"][1]):
            continue
        out["pois"].append({
            "id": r["id"], "position": [round(r["centroid"][0], 5), round(r["centroid"][1], 5)],
            "color": POI_COLORS.get(r["category"], [120, 120, 130, 200]),
            "radius": 26 if r["category"] in ("healthcare", "education") else 14,
            "tt": (f"<b>{_esc(r.get('name') or r['subcategory'])}</b><br/>"
                   f"{_esc(r['subcategory'])}<br/><i>click for full record</i>"),
        })
    return out


FEATURE_TYPES: Dict[str, Tuple[str, Any]] = {
    "building":   ("buildings", lambda r: True),
    "road":       ("roads", lambda r: True),
    "major_road": ("roads", lambda r: r.get("road_class") == "major"),
    "pedestrian_road": ("roads", lambda r: r.get("road_class") == "pedestrian"),
    "hospital":   ("pois", lambda r: r.get("category") == "healthcare"),
    "school":     ("pois", lambda r: r.get("category") == "education"),
    "park":       ("parks", lambda r: True),
    "water":      ("water", lambda r: True),
    "vegetation": ("vegetation", lambda r: True),
    "tree":       ("vegetation", lambda r: r.get("subcategory") in ("tree", "wood", "tree_row")),
    "crossing":   ("pois", lambda r: r.get("category") == "pedestrian_infra"
                   and "crossing" in str(r.get("subcategory"))),
    "bus_stop":   ("pois", lambda r: str(r.get("subcategory")) == "bus_stop"),
    "poi":        ("pois", lambda r: True),
    "observation": ("observations", lambda r: True),
}

TABLES = ("buildings", "roads", "pois", "parks", "water", "vegetation", "observations")


class EntityStore:


    CELL_M = 250.0

    def __init__(self, store: Dict[str, Any], cfg: Config) -> None:
        self.raw = store
        self.cfg = cfg
        self.meta = store.get("meta", {})
        self.tables: Dict[str, List[Dict[str, Any]]] = {t: list(store.get(t, [])) for t in TABLES}
        self.by_id: Dict[str, Dict[str, Any]] = {}
        for t, rows in self.tables.items():
            for r in rows:
                self.by_id[r["id"]] = r
        b = self.meta.get("bbox") or list(cfg.bbox)
        self.lat0, self.lon0 = float(b[0]), float(b[1])
        self.my = 110540.0
        self.mx = 111320.0 * math.cos(math.radians((float(b[0]) + float(b[2])) / 2))
        self._grid: Dict[Tuple[int, int], List[Tuple[str, int]]] = {}
        self._build_index()


    def _xy(self, lat: float, lon: float) -> Tuple[float, float]:
        return ((lon - self.lon0) * self.mx, (lat - self.lat0) * self.my)

    def _cell(self, lat: float, lon: float) -> Tuple[int, int]:
        x, y = self._xy(lat, lon)
        return (int(x // self.CELL_M), int(y // self.CELL_M))

    def _build_index(self) -> None:
        n = 0
        for t, rows in self.tables.items():
            for i, r in enumerate(rows):
                c = r.get("centroid")
                if not c:
                    continue
                self._grid.setdefault(self._cell(c[1], c[0]), []).append((t, i))
                n += 1
        LOG.debug("spatial index: %d entities in %d cells", n, len(self._grid))

    def candidates(self, lat: float, lon: float, radius_m: float,
                   tables: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:

        want = set(tables) if tables else set(TABLES)
        rings = int(radius_m // self.CELL_M) + 1
        cx, cy = self._cell(lat, lon)
        out: List[Dict[str, Any]] = []
        for i in range(cx - rings, cx + rings + 1):
            for j in range(cy - rings, cy + rings + 1):
                for (t, idx) in self._grid.get((i, j), ()):
                    if t in want:
                        out.append(self.tables[t][idx])
        return out


    def get(self, entity_id: str) -> Optional[Dict[str, Any]]:
        return self.by_id.get(entity_id)

    def select(self, feature_type: str) -> List[Dict[str, Any]]:
        if feature_type not in FEATURE_TYPES:
            raise KeyError(f"unknown feature_type '{feature_type}'; "
                           f"known: {sorted(FEATURE_TYPES)}")
        table, pred = FEATURE_TYPES[feature_type]
        return [r for r in self.tables.get(table, []) if pred(r)]

    def counts(self) -> Dict[str, int]:
        return {t: len(v) for t, v in self.tables.items()}


def entity_latlon(e: Dict[str, Any]) -> Tuple[float, float]:
    c = e["centroid"]
    return (float(c[1]), float(c[0]))


def entity_distance_m(a: Dict[str, Any], b: Dict[str, Any]) -> float:


    la, lo = entity_latlon(a)
    return point_entity_distance_m(la, lo, b)


def point_entity_distance_m(lat: float, lon: float, e: Dict[str, Any]) -> float:
    geom = e.get("path") or e.get("polygon")
    if geom and len(geom) > 1:
        return min(haversine_m(lat, lon, p[1], p[0]) for p in geom)
    c = e["centroid"]
    return haversine_m(lat, lon, c[1], c[0])


def cardinal_relation(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:

    la, lo = entity_latlon(a)
    lb, lob = entity_latlon(b)
    rel = []
    if la > lb:
        rel.append("north_of")
    elif la < lb:
        rel.append("south_of")
    if lo > lob:
        rel.append("east_of")
    elif lo < lob:
        rel.append("west_of")
    return rel


def is_inside(inner: Dict[str, Any], outer: Dict[str, Any]) -> bool:
    poly = outer.get("polygon")
    if not poly:
        return False
    c = inner["centroid"]
    return point_in_ring((c[0], c[1]), [(p[0], p[1]) for p in poly])


def bboxes_intersect(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    ga = a.get("polygon") or a.get("path") or [a["centroid"]]
    gb = b.get("polygon") or b.get("path") or [b["centroid"]]
    sa, wa, na, ea = bbox_of([(p[0], p[1]) for p in ga])
    sb, wb, nb, eb = bbox_of([(p[0], p[1]) for p in gb])
    return not (na < sb or nb < sa or ea < wb or eb < wa)


def circle_polygon(lat: float, lon: float, radius_m: float, n: int = 64) -> List[List[float]]:

    k = math.cos(math.radians(lat))
    ring = []
    for i in range(n + 1):
        a = 2 * math.pi * i / n
        dlat = (radius_m * math.cos(a)) / 110540.0
        dlon = (radius_m * math.sin(a)) / (111320.0 * max(1e-6, k))
        ring.append([round(lon + dlon, 6), round(lat + dlat, 6)])
    return ring


def _envelope(tool: str, args: Dict[str, Any], result: Any, summary: str,
              sources: List[str], ok: bool = True, error: Optional[str] = None) -> Dict[str, Any]:
    n = len(result) if isinstance(result, list) else (1 if result is not None else 0)
    return {"ok": ok, "tool": tool, "args": args, "result": result, "n": n,
            "summary": summary, "provenance": {"sources": sources, "computed_by": tool},
            "error": error}


class GeoTools:


    def __init__(self, es: EntityStore, cfg: Config) -> None:
        self.es = es
        self.cfg = cfg
        self._graph_cache: Dict[str, Any] = {}


    def search_place(self, name: str) -> Dict[str, Any]:

        q = (name or "").strip().lower()
        if not q:
            return _envelope("search_place", {"name": name}, None,
                             "empty place name", [], ok=False, error="empty query")

        for k, v in self.cfg.gazetteer.items():
            if k.lower() == q:
                return _envelope("search_place", {"name": name},
                                 {"name": k, "lat": v[0], "lon": v[1], "match": "gazetteer_exact"},
                                 f"'{k}' resolved from the configured gazetteer",
                                 ["config.yaml:gazetteer"])
        for k, v in self.cfg.gazetteer.items():
            kl = k.lower()
            if q in kl or kl.split(" (")[0] in q:
                return _envelope("search_place", {"name": name},
                                 {"name": k, "lat": v[0], "lon": v[1], "match": "gazetteer_partial"},
                                 f"'{name}' matched gazetteer entry '{k}'",
                                 ["config.yaml:gazetteer"])

        best = None
        for t in ("pois", "parks", "buildings", "roads", "water"):
            for r in self.es.tables.get(t, []):
                nm = (r.get("name") or "").lower()
                if not nm:
                    continue
                if nm == q:
                    best = (0, r)
                    break
                if q in nm:
                    best = min(best or (9, None), (1, r), key=lambda z: z[0])
            if best and best[0] == 0:
                break
        if best and best[1] is not None:
            r = best[1]
            return _envelope("search_place", {"name": name},
                             {"name": r.get("name"), "lat": r["centroid"][1],
                              "lon": r["centroid"][0], "entity_id": r["id"],
                              "match": "osm_name"},
                             f"'{name}' matched OSM feature '{r.get('name')}' ({r['id']})",
                             ["OpenStreetMap:name"])

        return _envelope("search_place", {"name": name}, None,
                         f"could not geocode '{name}'", [], ok=False,
                         error=f"'{name}' is not in the gazetteer and matches no named "
                               "OSM feature in the active region. Select the location on "
                               "the map, or add it to config.yaml:gazetteer.")

    def get_entity(self, entity_id: str) -> Dict[str, Any]:
        e = self.es.get(entity_id)
        if e is None:
            return _envelope("get_entity", {"entity_id": entity_id}, None,
                             "no such entity", [], ok=False, error=f"unknown id {entity_id}")
        return _envelope("get_entity", {"entity_id": entity_id}, e,
                         f"{e.get('feature_type')} {entity_id}", ["entity_store"])


    def find_features(self, feature_type: str, limit: int = 100000) -> Dict[str, Any]:
        try:
            rows = self.es.select(feature_type)[:limit]
        except KeyError as e:
            return _envelope("find_features", {"feature_type": feature_type}, [],
                             str(e), [], ok=False, error=str(e))
        return _envelope("find_features", {"feature_type": feature_type}, rows,
                         f"{len(rows)} {feature_type} features in the active region",
                         ["OpenStreetMap"])

    def find_within_radius(self, feature_type: str, lat: float, lon: float,
                           radius_m: float) -> Dict[str, Any]:

        try:
            table, pred = FEATURE_TYPES[feature_type]
        except KeyError as e:
            return _envelope("find_within_radius", {"feature_type": feature_type}, [],
                             str(e), [], ok=False, error=f"unknown feature_type {feature_type}")
        hits = []
        for r in self.es.candidates(lat, lon, radius_m + self.es.CELL_M, [table]):
            if not pred(r):
                continue
            d = point_entity_distance_m(lat, lon, r)
            if d <= radius_m:
                rr = dict(r)
                rr["_distance_m"] = round(d, 1)
                hits.append(rr)
        hits.sort(key=lambda r: r["_distance_m"])
        return _envelope("find_within_radius",
                         {"feature_type": feature_type, "lat": lat, "lon": lon,
                          "radius_m": radius_m}, hits,
                         f"{len(hits)} {feature_type} within {radius_m:.0f} m",
                         ["OpenStreetMap", "haversine"])

    def find_nearest(self, feature_type: str, lat: float, lon: float,
                     k: int = 1, max_radius_m: float = 8000.0) -> Dict[str, Any]:

        r = 250.0
        while r <= max_radius_m:
            res = self.find_within_radius(feature_type, lat, lon, r)
            if res["ok"] and len(res["result"]) >= k:
                out = res["result"][:k]
                return _envelope("find_nearest",
                                 {"feature_type": feature_type, "lat": lat, "lon": lon, "k": k},
                                 out, f"{len(out)} nearest {feature_type} "
                                      f"(search radius {r:.0f} m)",
                                 ["OpenStreetMap", "haversine"])
            r *= 2
        res = self.find_within_radius(feature_type, lat, lon, max_radius_m)
        out = res["result"][:k]
        if not out:
            return _envelope("find_nearest",
                             {"feature_type": feature_type, "lat": lat, "lon": lon, "k": k},
                             [], f"no {feature_type} within {max_radius_m:.0f} m", [],
                             ok=False,
                             error=f"no {feature_type} found within {max_radius_m:.0f} m "
                                   "of the requested location in the active region")
        return _envelope("find_nearest",
                         {"feature_type": feature_type, "lat": lat, "lon": lon, "k": k},
                         out, f"{len(out)} nearest {feature_type}", ["OpenStreetMap"])

    def filter_by_attribute(self, entities: List[Dict[str, Any]], field: str,
                            op: str, value: Any) -> Dict[str, Any]:
        ops = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
               "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
               "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
               "in": lambda a, b: a in b}
        if op not in ops:
            return _envelope("filter_by_attribute", {"field": field, "op": op}, [],
                             "bad operator", [], ok=False, error=f"unsupported op '{op}'")
        out, missing = [], 0
        for e in entities:
            v = e.get(field)
            if v is None:
                missing += 1
                continue
            try:
                if ops[op](v, value):
                    out.append(e)
            except TypeError:
                missing += 1
        summary = f"{len(out)} of {len(entities)} satisfy {field} {op} {value}"
        if missing:
            summary += f" ({missing} skipped: no '{field}' value)"
        return _envelope("filter_by_attribute",
                         {"field": field, "op": op, "value": value, "n_in": len(entities)},
                         out, summary, ["entity_store"])

    def buffer(self, lat: float, lon: float, radius_m: float) -> Dict[str, Any]:
        poly = circle_polygon(lat, lon, radius_m)
        return _envelope("buffer", {"lat": lat, "lon": lon, "radius_m": radius_m},
                         {"polygon": poly, "center": [lon, lat], "radius_m": radius_m},
                         f"{radius_m:.0f} m buffer around ({lat:.5f}, {lon:.5f})",
                         ["geodesic buffer"])

    def distance(self, a_id: str, b_id: str) -> Dict[str, Any]:
        a, b = self.es.get(a_id), self.es.get(b_id)
        if not a or not b:
            return _envelope("distance", {"a": a_id, "b": b_id}, None, "missing entity", [],
                             ok=False, error="one or both entity ids are unknown")
        d = entity_distance_m(a, b)
        return _envelope("distance", {"a": a_id, "b": b_id}, {"distance_m": round(d, 1)},
                         f"{d:.0f} m between {a_id} and {b_id}", ["haversine"])

    def spatial_join(self, left: List[Dict[str, Any]], right_type: str,
                     max_distance_m: float, mode: str = "any") -> Dict[str, Any]:


        try:
            table, pred = FEATURE_TYPES[right_type]
        except KeyError:
            return _envelope("spatial_join", {"right_type": right_type}, [], "unknown type",
                             [], ok=False, error=f"unknown feature_type {right_type}")
        out = []
        for e in left:
            geom = e.get("path") or e.get("polygon") or [e["centroid"]]
            probe = geom[:: max(1, len(geom) // 12)] or [e["centroid"]]
            matches: Dict[str, float] = {}
            for p in probe:
                for r in self.es.candidates(p[1], p[0], max_distance_m + self.es.CELL_M, [table]):
                    if not pred(r):
                        continue
                    d = point_entity_distance_m(p[1], p[0], r)
                    if d <= max_distance_m:
                        matches[r["id"]] = min(matches.get(r["id"], 1e18), d)
            keep = (len(matches) > 0) if mode == "any" else (len(matches) == 0)
            if keep:
                ee = dict(e)
                ee["_join_ids"] = sorted(matches, key=lambda k: matches[k])[:20]
                ee["_join_n"] = len(matches)
                ee["_join_min_m"] = round(min(matches.values()), 1) if matches else None
                out.append(ee)
        out.sort(key=lambda r: -r["_join_n"])
        return _envelope("spatial_join",
                         {"right_type": right_type, "max_distance_m": max_distance_m,
                          "mode": mode, "n_left": len(left)}, out,
                         f"{len(out)} of {len(left)} features have "
                         f"{'at least one' if mode == 'any' else 'no'} "
                         f"{right_type} within {max_distance_m:.0f} m",
                         ["OpenStreetMap", "haversine"])

    def spatial_intersection(self, entities: List[Dict[str, Any]],
                             polygon: List[List[float]]) -> Dict[str, Any]:
        ring = [(p[0], p[1]) for p in polygon]
        out = [e for e in entities if point_in_ring((e["centroid"][0], e["centroid"][1]), ring)]
        return _envelope("spatial_intersection", {"n_in": len(entities)}, out,
                         f"{len(out)} of {len(entities)} lie inside the polygon",
                         ["point-in-polygon"])

    def calculate_area(self, entity_id: str) -> Dict[str, Any]:
        e = self.es.get(entity_id)
        if not e:
            return _envelope("calculate_area", {"entity_id": entity_id}, None, "unknown", [],
                             ok=False, error="unknown entity")
        poly = e.get("polygon")
        if not poly:
            return _envelope("calculate_area", {"entity_id": entity_id}, None,
                             "entity has no polygon", [], ok=False,
                             error=f"{entity_id} has no areal geometry; area is undefined")
        a = polygon_area_m2([(p[0], p[1]) for p in poly])
        return _envelope("calculate_area", {"entity_id": entity_id},
                         {"area_m2": round(a, 1), "area_km2": round(a / 1e6, 5)},
                         f"{a:,.0f} m²", ["shoelace on local ENU projection"])

    def calculate_building_density(self, cell_m: float = 250.0,
                                   top_k: int = 25) -> Dict[str, Any]:

        es = self.es
        cells: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for b in es.tables["buildings"]:
            c = b["centroid"]
            x, y = es._xy(c[1], c[0])
            key = (int(x // cell_m), int(y // cell_m))
            d = cells.setdefault(key, {"n": 0, "floor_area": 0.0, "ids": []})
            d["n"] += 1
            d["floor_area"] += float(b.get("footprint_area_m2") or 0.0)
            if len(d["ids"]) < 50:
                d["ids"].append(b["id"])
        ha = (cell_m * cell_m) / 10000.0
        out = []
        for (i, j), d in cells.items():
            lon0 = es.lon0 + (i * cell_m) / es.mx
            lat0 = es.lat0 + (j * cell_m) / es.my
            lon1 = es.lon0 + ((i + 1) * cell_m) / es.mx
            lat1 = es.lat0 + ((j + 1) * cell_m) / es.my
            out.append({
                "id": f"CELL_{i}_{j}", "count": d["n"],
                "density_per_ha": round(d["n"] / ha, 2),
                "built_ratio": round(d["floor_area"] / (cell_m * cell_m), 3),
                "centroid": [round((lon0 + lon1) / 2, 6), round((lat0 + lat1) / 2, 6)],
                "polygon": [[round(lon0, 6), round(lat0, 6)], [round(lon1, 6), round(lat0, 6)],
                            [round(lon1, 6), round(lat1, 6)], [round(lon0, 6), round(lat1, 6)],
                            [round(lon0, 6), round(lat0, 6)]],
                "building_ids": d["ids"],
            })
        out.sort(key=lambda c: -c["count"])
        return _envelope("calculate_building_density", {"cell_m": cell_m}, out[:top_k],
                         f"top {min(top_k, len(out))} of {len(out)} cells "
                         f"({cell_m:.0f} m grid), max {out[0]['density_per_ha'] if out else 0} "
                         "buildings/ha", ["OpenStreetMap footprints"])

    def find_roads_near_feature(self, entity_id: str, radius_m: float = 200.0) -> Dict[str, Any]:
        e = self.es.get(entity_id)
        if not e:
            return _envelope("find_roads_near_feature", {"entity_id": entity_id}, [],
                             "unknown entity", [], ok=False, error="unknown entity")
        lat, lon = entity_latlon(e)
        return self.find_within_radius("road", lat, lon, radius_m)

    def find_pois_near_feature(self, entity_id: str, radius_m: float = 500.0) -> Dict[str, Any]:
        e = self.es.get(entity_id)
        if not e:
            return _envelope("find_pois_near_feature", {"entity_id": entity_id}, [],
                             "unknown entity", [], ok=False, error="unknown entity")
        lat, lon = entity_latlon(e)
        return self.find_within_radius("poi", lat, lon, radius_m)

    def describe_location(self, lat: float, lon: float, radius_m: float = 300.0) -> Dict[str, Any]:

        parts: Dict[str, Any] = {}
        for ft in ("road", "building", "hospital", "school", "park", "vegetation", "water"):
            res = self.find_within_radius(ft, lat, lon, radius_m)
            rows = res["result"] if res["ok"] else []
            parts[ft] = {
                "count": len(rows),
                "nearest": ({"id": rows[0]["id"], "name": rows[0].get("name"),
                             "distance_m": rows[0]["_distance_m"]} if rows else None),
            }
        nh = self.find_nearest("hospital", lat, lon, 1)
        parts["nearest_hospital_any_distance"] = (
            {"id": nh["result"][0]["id"], "name": nh["result"][0].get("name"),
             "distance_m": nh["result"][0]["_distance_m"]} if nh["ok"] and nh["result"] else None)
        named_road = None
        rr = self.find_within_radius("road", lat, lon, max(radius_m, 400))
        for r in rr["result"]:
            if r.get("name"):
                named_road = {"id": r["id"], "name": r["name"], "distance_m": r["_distance_m"]}
                break
        parts["nearest_named_road"] = named_road
        return _envelope("describe_location", {"lat": lat, "lon": lon, "radius_m": radius_m},
                         parts, f"GIS context within {radius_m:.0f} m", ["OpenStreetMap"])


__all__ = [name for name in globals() if not name.startswith("__")]
