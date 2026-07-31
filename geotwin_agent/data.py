from __future__ import annotations

from .foundation import *

OSM_LICENSE = "ODbL 1.0 -- (c) OpenStreetMap contributors"


LAYER_QUERIES: Dict[str, str] = {
    "buildings": '''
        way["building"]({bbox});
        relation["building"]["type"="multipolygon"]({bbox});
    ''',
    "roads": '''
        way["highway"]({bbox});
    ''',
    "hospitals": '''
        node["amenity"~"^(hospital|clinic|doctors)$"]({bbox});
        way["amenity"~"^(hospital|clinic|doctors)$"]({bbox});
        node["healthcare"]({bbox});
    ''',
    "schools": '''
        node["amenity"~"^(school|college|university|kindergarten)$"]({bbox});
        way["amenity"~"^(school|college|university|kindergarten)$"]({bbox});
    ''',
    "parks": '''
        way["leisure"~"^(park|garden|playground|pitch|nature_reserve)$"]({bbox});
        relation["leisure"~"^(park|garden|nature_reserve)$"]({bbox});
    ''',
    "water": '''
        way["natural"="water"]({bbox});
        way["waterway"~"^(river|stream|canal|drain)$"]({bbox});
        relation["natural"="water"]({bbox});
    ''',
    "vegetation": '''
        way["landuse"~"^(forest|grass|meadow|village_green|recreation_ground)$"]({bbox});
        way["natural"~"^(wood|scrub|tree_row|grassland)$"]({bbox});
        node["natural"="tree"]({bbox});
    ''',
    "pois": '''
        node["amenity"~"^(police|fire_station|bank|pharmacy|restaurant|cafe|fuel|place_of_worship|marketplace|bus_station)$"]({bbox});
        node["shop"]({bbox});
        node["tourism"~"^(hotel|museum|attraction)$"]({bbox});
    ''',


    "crossings": '''
        node["highway"="crossing"]({bbox});
        node["footway"="crossing"]({bbox});
        way["footway"="crossing"]({bbox});
        node["highway"="bus_stop"]({bbox});
    ''',
}


def _bbox_str(bbox: Tuple[float, float, float, float]) -> str:
    return f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"


def build_overpass_query(layer: str, bbox: Tuple[float, float, float, float], timeout_s: int) -> str:
    body = LAYER_QUERIES[layer].format(bbox=_bbox_str(bbox))

    return f"[out:json][timeout:{timeout_s}];\n(\n{body}\n);\nout geom;\n"


def _cache_key(layer: str, bbox: Tuple[float, float, float, float]) -> str:
    h = hashlib.sha1(f"{layer}|{_bbox_str(bbox)}".encode()).hexdigest()[:12]
    return f"{layer}_{h}.json"


def fetch_layer(layer: str, cfg: Config, root: Path = HERE, force: bool = False) -> Dict[str, Any]:


    paths = cfg.paths(root)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    cache_file = paths["raw"] / _cache_key(layer, cfg.bbox)

    if cache_file.exists() and not force:
        age_days = (time.time() - cache_file.stat().st_mtime) / 86400.0
        if age_days <= cfg.cache_ttl_days:
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                LOG.info("[cache] %-11s %6d elements  (age %.1f d)  %s",
                         layer, len(data.get("elements", [])), age_days, cache_file.name)
                return data
            except Exception as e:
                LOG.warning("corrupt cache %s (%s) -- refetching", cache_file.name, e)
        else:
            LOG.info("[cache] %s expired (%.1f d > %d d) -- refetching",
                     layer, age_days, cfg.cache_ttl_days)

    if not _HAS_REQUESTS:
        raise RuntimeError(
            "`requests` is not installed and no cache exists for layer "
            f"'{layer}'.  Run: pip install requests    "
            "(or use `python -m geotwin_agent download --synthetic` for an "
            "offline, clearly-labelled demo dataset)."
        )

    query = build_overpass_query(layer, cfg.bbox, cfg.overpass_timeout_s)
    last_err: Optional[Exception] = None
    empty_from: List[str] = []
    empty_payload: Optional[Dict[str, Any]] = None
    for attempt in range(1, cfg.overpass_retries + 1):
        for url in cfg.overpass_endpoints:
            try:
                LOG.info("[osm]   %-11s attempt %d via %s", layer, attempt, url.split("/")[2])
                t0 = time.time()
                resp = requests.post(
                    url, data={"data": query},
                    timeout=cfg.overpass_timeout_s + 30,
                    headers={"User-Agent": f"{APP_NAME}/{VERSION} (research prototype)"},
                )
                if resp.status_code == 429 or resp.status_code == 504:
                    raise RuntimeError(f"HTTP {resp.status_code} (server busy)")
                resp.raise_for_status()
                data = resp.json()
                n = len(data.get("elements", []))
                data["_geotwin"] = {
                    "layer": layer, "bbox": list(cfg.bbox), "endpoint": url,
                    "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "license": OSM_LICENSE, "query": query,
                }


                if n == 0:
                    empty_from.append(url)
                    empty_payload = data
                    LOG.warning("[osm]   %s returned 0 elements from %s -- "
                                "not caching, trying another endpoint",
                                layer, url.split("/")[2])
                    continue
                cache_file.write_text(json.dumps(data), encoding="utf-8")
                LOG.info("[osm]   %-11s %6d elements in %.1fs -> %s",
                         layer, n, time.time() - t0, cache_file.name)
                return data
            except Exception as e:
                last_err = e
                LOG.warning("[osm]   %s failed on %s: %s", layer, url.split("/")[2], e)
        time.sleep(min(30, 5 * attempt))


    if empty_payload is not None and len(set(empty_from)) >= min(2, len(cfg.overpass_endpoints)):
        empty_payload["_geotwin"]["empty_confirmed_by"] = sorted(set(empty_from))
        cache_file.write_text(json.dumps(empty_payload), encoding="utf-8")
        LOG.warning("[osm]   %s is EMPTY and confirmed empty by %d endpoints "
                    "-- caching an empty layer", layer, len(set(empty_from)))
        return empty_payload
    raise RuntimeError(
        f"all Overpass endpoints failed for layer '{layer}': last_error={last_err}; "
        f"empty_responses_from={sorted(set(empty_from)) or 'none'}")


def synthesise_layer(layer: str, cfg: Config, seed: int = 42) -> Dict[str, Any]:


    rng = random.Random(seed + sum(map(ord, layer)))
    s, w, n, e = cfg.bbox
    els: List[Dict[str, Any]] = []
    counts = {"buildings": 400, "roads": 120, "hospitals": 8, "schools": 14,
              "parks": 12, "water": 5, "vegetation": 25, "pois": 40}

    base = 1000 * (list(LAYER_QUERIES).index(layer) if layer in LAYER_QUERIES else 9)
    for i in range(counts.get(layer, 10)):
        i = base + i
        lat = rng.uniform(s + 0.005, n - 0.005)
        lon = rng.uniform(w + 0.005, e - 0.005)
        if layer == "buildings":
            d = rng.uniform(0.00015, 0.00060)
            geom = [{"lat": lat, "lon": lon}, {"lat": lat, "lon": lon + d},
                    {"lat": lat + d * 0.7, "lon": lon + d}, {"lat": lat + d * 0.7, "lon": lon},
                    {"lat": lat, "lon": lon}]
            mode = i % 3
            tags = {"building": rng.choice(["yes", "house", "apartments", "commercial", "office"])}
            if mode == 0:
                tags["height"] = f"{rng.randint(4, 60)} m"
            elif mode == 1:
                tags["building:levels"] = str(rng.randint(1, 20))
            els.append({"type": "way", "id": 900000 + i, "tags": tags, "geometry": geom,
                        "_synthetic": True})
        elif layer == "roads":
            k = rng.randint(3, 7)
            geom = [{"lat": lat + j * rng.uniform(-0.002, 0.002),
                     "lon": lon + j * rng.uniform(-0.002, 0.002)} for j in range(k)]
            els.append({"type": "way", "id": 800000 + i,
                        "tags": {"highway": rng.choice(
                            ["primary", "secondary", "residential", "service", "footway", "trunk"]),
                                 "name": f"Synthetic Road {i}"},
                        "geometry": geom, "_synthetic": True})
        elif layer in ("parks", "water", "vegetation"):
            d = rng.uniform(0.0008, 0.0030)
            geom = [{"lat": lat, "lon": lon}, {"lat": lat, "lon": lon + d},
                    {"lat": lat + d, "lon": lon + d}, {"lat": lat + d, "lon": lon},
                    {"lat": lat, "lon": lon}]
            tags = ({"leisure": "park", "name": f"Synthetic Park {i}"} if layer == "parks"
                    else {"natural": "water", "name": f"Synthetic Water {i}"} if layer == "water"
                    else {"landuse": "grass"})
            els.append({"type": "way", "id": 700000 + i, "tags": tags, "geometry": geom,
                        "_synthetic": True})
        else:
            am = ({"hospitals": "hospital", "schools": "school"}.get(layer)
                  or rng.choice(["bank", "pharmacy", "restaurant", "police"]))
            els.append({"type": "node", "id": 600000 + i, "lat": lat, "lon": lon,
                        "tags": {"amenity": am, "name": f"Synthetic {am.title()} {i}"},
                        "_synthetic": True})
    return {"elements": els, "_geotwin": {
        "layer": layer, "bbox": list(cfg.bbox), "endpoint": "SYNTHETIC",
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "license": "synthetic test fixture -- NOT real geographic data",
        "synthetic": True}}


def download_all(cfg: Config, root: Path = HERE, force: bool = False,
                 synthetic: bool = False, layers: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    layers = layers or list(LAYER_QUERIES)
    out: Dict[str, Dict[str, Any]] = {}
    paths = cfg.paths(root)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    for layer in layers:
        try:
            if synthetic:
                data = synthesise_layer(layer, cfg)
                (paths["raw"] / _cache_key(layer, cfg.bbox)).write_text(json.dumps(data), encoding="utf-8")
                LOG.warning("[SYNTHETIC] %-11s %d mock elements (NOT real data)",
                            layer, len(data["elements"]))
            else:
                data = fetch_layer(layer, cfg, root, force=force)
            out[layer] = data
        except Exception as e:
            LOG.error("layer '%s' unavailable: %s", layer, e)
            out[layer] = {"elements": [], "_geotwin": {"layer": layer, "error": str(e)}}
    return out


MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary", "motorway_link",
               "trunk_link", "primary_link", "secondary_link"}
MINOR_ROADS = {"tertiary", "tertiary_link", "residential", "unclassified",
               "living_street", "service", "track"}
PEDESTRIAN_ROADS = {"footway", "path", "pedestrian", "steps", "cycleway", "corridor"}


def _geom_lonlat(el: Dict[str, Any]) -> List[Tuple[float, float]]:

    if "geometry" in el and el["geometry"]:
        return [(float(g["lon"]), float(g["lat"])) for g in el["geometry"] if g]
    if el.get("type") == "relation":
        ring: List[Tuple[float, float]] = []
        for m in el.get("members", []):
            if m.get("role") in ("outer", "") and m.get("geometry"):
                ring.extend((float(g["lon"]), float(g["lat"])) for g in m["geometry"])
        return ring
    if "lat" in el and "lon" in el:
        return [(float(el["lon"]), float(el["lat"]))]
    return []


def _close_ring(ring: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(ring) >= 3 and ring[0] != ring[-1]:
        ring = ring + [ring[0]]
    return ring


def _prov(el: Dict[str, Any], layer: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    synthetic = bool(el.get("_synthetic") or meta.get("synthetic"))
    return {
        "data_source": "synthetic_demo" if synthetic else "openstreetmap",
        "osm_type": el.get("type"),
        "osm_id": el.get("id"),
        "layer": layer,
        "retrieved_at": meta.get("retrieved_at"),
        "license": meta.get("license", OSM_LICENSE),
    }


def normalise(raw: Dict[str, Dict[str, Any]], cfg: Config) -> Dict[str, Any]:


    bbox = cfg.bbox
    out: Dict[str, List[Dict[str, Any]]] = {
        "buildings": [], "roads": [], "pois": [], "vegetation": [], "water": [], "parks": []
    }
    dropped = {"no_geometry": 0, "outside_bbox": 0, "degenerate": 0, "duplicate_id": 0}


    seen_ids: set = set()

    def _reg(layer_key: str, rec: Dict[str, Any]) -> None:
        if rec["id"] in seen_ids:
            dropped["duplicate_id"] += 1
            return
        seen_ids.add(rec["id"])
        out[layer_key].append(rec)


    meta = raw.get("buildings", {}).get("_geotwin", {})
    for el in raw.get("buildings", {}).get("elements", []):
        ring = _close_ring(_geom_lonlat(el))
        if len(ring) < 4:
            dropped["no_geometry" if len(ring) == 0 else "degenerate"] += 1
            continue
        tags = el.get("tags", {}) or {}
        cx, cy = polygon_centroid(ring)
        if not in_bbox(cy, cx, bbox, margin_deg=0.01):
            dropped["outside_bbox"] += 1
            continue
        h, src, conf, levels = estimate_building_height(tags, cfg)
        area = polygon_area_m2(ring)
        _reg("buildings", {
            "id": f"BLD_{el.get('type','w')[0]}{el.get('id')}",
            "name": tags.get("name"),
            "feature_type": "building",
            "building_type": tags.get("building", "yes"),
            "polygon": [[round(x, 6), round(y, 6)] for x, y in ring],
            "centroid": [round(cx, 6), round(cy, 6)],
            "height_m": h,
            "height_source": src,
            "height_confidence": conf,
            "levels": levels,
            "footprint_area_m2": round(area, 1),
            "floor_area_m2": round(area * max(1.0, (levels or h / cfg.level_height_m)), 1),
            "address": " ".join(filter(None, [tags.get("addr:housenumber"), tags.get("addr:street")])) or None,
            "tags": tags,
            "provenance": _prov(el, "buildings", meta),
        })


    meta = raw.get("roads", {}).get("_geotwin", {})
    for el in raw.get("roads", {}).get("elements", []):
        path = _geom_lonlat(el)
        if len(path) < 2:
            dropped["no_geometry"] += 1
            continue
        tags = el.get("tags", {}) or {}
        hw = str(tags.get("highway", "unclassified"))
        if hw in MAJOR_ROADS:
            cls = "major"
        elif hw in PEDESTRIAN_ROADS:
            cls = "pedestrian"
        elif hw in MINOR_ROADS:
            cls = "minor"
        else:
            cls = "other"
        mid = path[len(path) // 2]
        _reg("roads", {
            "id": f"RD_{el.get('id')}",
            "name": tags.get("name"),
            "feature_type": "road",
            "road_type": hw,
            "road_class": cls,
            "path": [[round(x, 6), round(y, 6)] for x, y in path],
            "centroid": [round(mid[0], 6), round(mid[1], 6)],
            "length_m": round(path_length_m(path), 1),

            "pedestrian_access": tags.get("foot") not in ("no",) and hw not in
                                 ("motorway", "motorway_link", "trunk_link"),
            "vehicle_access": hw not in PEDESTRIAN_ROADS and tags.get("motor_vehicle") != "no",
            "oneway": tags.get("oneway") == "yes",
            "lanes": tags.get("lanes"),
            "surface": tags.get("surface"),
            "tags": tags,
            "provenance": _prov(el, "roads", meta),
        })


    for layer, category in (("hospitals", "healthcare"), ("schools", "education"),
                            ("pois", "poi"), ("crossings", "pedestrian_infra")):
        meta = raw.get(layer, {}).get("_geotwin", {})
        for el in raw.get(layer, {}).get("elements", []):
            geom = _geom_lonlat(el)
            if not geom:
                dropped["no_geometry"] += 1
                continue
            ring = _close_ring(geom) if len(geom) >= 3 else geom
            cx, cy = polygon_centroid(ring) if len(ring) >= 4 else ring[0]
            if not in_bbox(cy, cx, bbox, margin_deg=0.01):
                dropped["outside_bbox"] += 1
                continue
            tags = el.get("tags", {}) or {}
            sub = (tags.get("amenity") or tags.get("healthcare") or tags.get("shop")
                   or tags.get("tourism") or tags.get("highway") or tags.get("footway")
                   or "unknown")
            _reg("pois", {
                "id": f"POI_{el.get('type','n')[0]}{el.get('id')}",
                "name": tags.get("name"),
                "feature_type": "poi",
                "category": category,
                "subcategory": str(sub),
                "centroid": [round(cx, 6), round(cy, 6)],
                "polygon": ([[round(x, 6), round(y, 6)] for x, y in ring] if len(ring) >= 4 else None),
                "tags": tags,
                "provenance": _prov(el, layer, meta),
            })


    for layer, key, ftype in (("parks", "parks", "park"),
                              ("vegetation", "vegetation", "vegetation"),
                              ("water", "water", "water")):
        meta = raw.get(layer, {}).get("_geotwin", {})
        for el in raw.get(layer, {}).get("elements", []):
            geom = _geom_lonlat(el)
            if not geom:
                dropped["no_geometry"] += 1
                continue
            tags = el.get("tags", {}) or {}


            is_point = len(geom) == 1
            is_line = (not is_point) and ((ftype == "water" and "waterway" in tags) or len(geom) < 3)
            ring = geom if (is_line or is_point) else _close_ring(geom)
            cx, cy = (polygon_centroid(ring) if (not is_line and not is_point and len(ring) >= 4)
                      else ring[len(ring) // 2])
            if not in_bbox(cy, cx, bbox, margin_deg=0.01):
                dropped["outside_bbox"] += 1
                continue
            rec = {
                "id": f"{ftype.upper()[:3]}_{el.get('type','w')[0]}{el.get('id')}",
                "name": tags.get("name"),
                "feature_type": ftype,
                "subcategory": str(tags.get("leisure") or tags.get("landuse")
                                   or tags.get("natural") or tags.get("waterway") or ftype),
                "geometry_kind": "point" if is_point else ("line" if is_line else "polygon"),
                "centroid": [round(cx, 6), round(cy, 6)],
                "polygon": (None if (is_line or is_point)
                            else [[round(x, 6), round(y, 6)] for x, y in ring]),
                "path": ([[round(x, 6), round(y, 6)] for x, y in ring] if is_line else None),
                "area_m2": (0.0 if (is_line or is_point) else round(polygon_area_m2(ring), 1)),


                "confidence": 0.9,
                "tags": tags,
                "provenance": _prov(el, layer, meta),
            }
            _reg(key, rec)

    synthetic = any(
        r.get("_geotwin", {}).get("synthetic") for r in raw.values() if isinstance(r, dict)
    )
    store: Dict[str, Any] = {
        "meta": {
            "app": APP_NAME, "version": VERSION, "stage": STAGE,
            "region": cfg.active_region,
            "region_label": cfg.region.get("label"),
            "bbox": list(cfg.bbox), "center": list(cfg.center),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "synthetic": bool(synthetic),
            "license": OSM_LICENSE,
            "height_model": {
                "level_height_m": cfg.level_height_m,
                "fallback_height_m": cfg.fallback_height_m,
                "type_defaults": DEFAULT_TYPE_HEIGHTS,
            },
            "dropped": dropped,
        }
    }
    store.update(out)
    for k, v in out.items():
        LOG.info("[build] %-11s %6d entities", k, len(v))
    LOG.info("[build] dropped: %s", dropped)
    return store


def build_entities(cfg: Config, root: Path = HERE, force_download: bool = False,
                   synthetic: bool = False) -> Dict[str, Any]:
    raw: Dict[str, Dict[str, Any]] = {}
    paths = cfg.paths(root)
    for layer in LAYER_QUERIES:
        f = paths["raw"] / _cache_key(layer, cfg.bbox)
        if f.exists() and not force_download:
            try:
                raw[layer] = json.loads(f.read_text(encoding="utf-8"))
                continue
            except Exception as e:
                LOG.warning("cache read failed for %s: %s", layer, e)
        if synthetic:
            raw[layer] = synthesise_layer(layer, cfg)
        else:
            try:
                raw[layer] = fetch_layer(layer, cfg, root, force=force_download)
            except Exception as e:
                LOG.error("cannot obtain layer %s: %s", layer, e)
                raw[layer] = {"elements": [], "_geotwin": {"layer": layer, "error": str(e)}}
    store = normalise(raw, cfg)
    paths["entities"].parent.mkdir(parents=True, exist_ok=True)
    paths["entities"].write_text(json.dumps(store), encoding="utf-8")
    LOG.info("[build] wrote %s (%.1f MB)", paths["entities"].name,
             paths["entities"].stat().st_size / 1e6)
    return store


def load_entities(cfg: Config, root: Path = HERE) -> Optional[Dict[str, Any]]:
    p = cfg.paths(root)["entities"]
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        LOG.error("entity store unreadable (%s): %s", p, e)
        return None


def quality_report(store: Dict[str, Any]) -> Dict[str, Any]:
    b = store.get("buildings", [])
    src_counts: Dict[str, int] = {}
    for r in b:
        src_counts[r["height_source"]] = src_counts.get(r["height_source"], 0) + 1
    named = sum(1 for r in b if r.get("name"))
    roads = store.get("roads", [])
    road_cls: Dict[str, int] = {}
    for r in roads:
        road_cls[r["road_class"]] = road_cls.get(r["road_class"], 0) + 1
    heights = [r["height_m"] for r in b] or [0.0]
    return {
        "counts": {k: len(v) for k, v in store.items() if isinstance(v, list)},
        "building_height_provenance": src_counts,
        "building_height_observed_pct": round(100.0 * src_counts.get("observed_osm", 0) / max(1, len(b)), 2),
        "buildings_named_pct": round(100.0 * named / max(1, len(b)), 2),
        "height_min_m": round(min(heights), 2),
        "height_max_m": round(max(heights), 2),
        "height_mean_m": round(sum(heights) / len(heights), 2),
        "total_footprint_km2": round(sum(r.get("footprint_area_m2", 0) for r in b) / 1e6, 4),
        "road_classes": road_cls,
        "road_network_km": round(sum(r.get("length_m", 0) for r in roads) / 1000.0, 2),
        "dropped": store.get("meta", {}).get("dropped", {}),
        "synthetic": store.get("meta", {}).get("synthetic", False),
    }


__all__ = [name for name in globals() if not name.startswith("__")]
