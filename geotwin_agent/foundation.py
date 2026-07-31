from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


try:
    import yaml
    _HAS_YAML = True
except Exception:
    yaml = None
    _HAS_YAML = False

try:
    import requests
    _HAS_REQUESTS = True
except Exception:
    requests = None
    _HAS_REQUESTS = False

try:
    from shapely.geometry import Polygon as _ShapelyPolygon
    _HAS_SHAPELY = True
except Exception:
    _ShapelyPolygon = None
    _HAS_SHAPELY = False


APP_NAME = "GeoTwin-Agent"
STAGE = 7
VERSION = "1.0.0"
HERE = Path(__file__).resolve().parent.parent


LOG = logging.getLogger("geotwin")


def setup_logging(log_dir: Path, verbose: bool = False) -> None:

    log_dir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.DEBUG if verbose else logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    LOG.addHandler(sh)
    fh = logging.FileHandler(log_dir / "geotwin.log", encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    LOG.addHandler(fh)


DEFAULT_REGIONS: Dict[str, Dict[str, Any]] = {
    "islamabad_pilot": {
        "label": "Islamabad pilot -- F-6 / F-7 / F-8 / Blue Area",
        "bbox": [33.680, 72.970, 33.740, 73.090],
        "center": [33.7100, 73.0450],
    },
    "islamabad_extended": {
        "label": "Islamabad extended -- F-5..F-11, G-sectors, Blue Area",
        "bbox": [33.655, 72.930, 33.755, 73.110],
        "center": [33.7050, 73.0200],
    },
}


DEFAULT_GAZETTEER: Dict[str, List[float]] = {
    "F-6 Markaz (Super Market)": [33.7220, 73.0740],
    "F-7 Markaz (Jinnah Super)": [33.7180, 73.0530],
    "F-8 Markaz": [33.7050, 72.9950],
    "F-10 Markaz": [33.6930, 72.9550],
    "Blue Area (Jinnah Avenue)": [33.7160, 73.0640],
    "Faisal Mosque": [33.7295, 73.0372],
    "PIMS Hospital": [33.7060, 73.0530],
    "Centaurus Mall": [33.7080, 73.0500],
}


DEFAULT_TYPE_HEIGHTS: Dict[str, float] = {
    "house": 4.5, "detached": 5.0, "bungalow": 4.5, "residential": 9.0,
    "apartments": 15.0, "dormitory": 12.0, "hotel": 18.0,
    "commercial": 12.0, "retail": 9.0, "supermarket": 8.0, "office": 15.0,
    "industrial": 9.0, "warehouse": 9.0, "hangar": 10.0,
    "school": 9.0, "university": 12.0, "college": 12.0, "kindergarten": 4.5,
    "hospital": 15.0, "clinic": 8.0,
    "mosque": 12.0, "church": 12.0, "temple": 12.0, "civic": 12.0,
    "government": 15.0, "public": 12.0, "train_station": 10.0,
    "garage": 3.0, "garages": 3.0, "shed": 3.0, "hut": 3.0, "roof": 3.0,
    "construction": 6.0, "service": 4.0, "toilets": 3.0,
    "yes": 6.0,
}

HEIGHT_CONFIDENCE = {
    "observed_osm": 0.95,
    "inferred_levels": 0.70,
    "default_estimate": 0.30,
}


OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

CARTO_STYLES = {
    "light (positron)": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    "dark (dark-matter)": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    "streets (voyager)": "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
}


@dataclass
class Config:

    project_name: str = APP_NAME
    active_region: str = "islamabad_pilot"
    regions: Dict[str, Dict[str, Any]] = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_REGIONS)))
    gazetteer: Dict[str, List[float]] = field(default_factory=lambda: dict(DEFAULT_GAZETTEER))


    cache_dir: str = "cache"
    log_dir: str = "logs"


    florence_model_path: str = "/2023220040/phd/vlm_ungli/contribution2/florence/florence"
    florence_allow_download: bool = False


    llm_model_path: str = ""


    device: str = "cuda:0"
    allow_cpu_fallback: bool = False


    overpass_endpoints: List[str] = field(default_factory=lambda: list(OVERPASS_ENDPOINTS))
    overpass_timeout_s: int = 240
    overpass_retries: int = 3
    cache_ttl_days: int = 30


    level_height_m: float = 3.0
    roof_level_height_m: float = 2.0
    fallback_height_m: float = 6.0
    min_height_m: float = 2.0
    max_plausible_height_m: float = 200.0


    max_buildings_render: int = 25000
    max_roads_render: int = 20000
    default_pitch: float = 50.0
    default_bearing: float = 0.0
    default_zoom: float = 13.5


    @property
    def region(self) -> Dict[str, Any]:
        if self.active_region not in self.regions:
            raise KeyError(
                f"active_region '{self.active_region}' not in regions "
                f"{list(self.regions)} -- fix config.yaml"
            )
        return self.regions[self.active_region]

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        b = self.region["bbox"]
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    @property
    def center(self) -> Tuple[float, float]:
        c = self.region.get("center") or [
            (self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2
        ]
        return (float(c[0]), float(c[1]))

    def paths(self, root: Path = HERE) -> Dict[str, Path]:
        return {
            "cache": root / self.cache_dir,
            "logs": root / self.log_dir,
            "raw": root / self.cache_dir / "raw",
            "entities": root / self.cache_dir / f"entities_{self.active_region}.json",
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _config_path(root: Path = HERE) -> Path:

    for name in ("config.yaml", "config.yml", "config.json"):
        p = root / name
        if p.exists():
            return p
    return root / ("config.yaml" if _HAS_YAML else "config.json")


def load_config(path: Optional[Path] = None) -> Config:
    p = path or _config_path()
    cfg = Config()
    if not p.exists():
        LOG.debug("no config file at %s -- using built-in defaults", p)
        return cfg
    try:
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            if not _HAS_YAML:
                raise RuntimeError(
                    f"{p.name} is YAML but pyyaml is not installed. "
                    "Run: pip install pyyaml   (or delete config.yaml and use config.json)"
                )
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
    except Exception as e:
        LOG.error("failed to read config %s: %s -- falling back to defaults", p, e)
        return cfg
    for k, v in data.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
        else:
            LOG.warning("unknown config key ignored: %s", k)
    return cfg


def save_config(cfg: Config, path: Optional[Path] = None) -> Path:
    p = path or _config_path()
    data = cfg.to_dict()
    if p.suffix in (".yaml", ".yml") and _HAS_YAML:
        p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        p = p.with_suffix(".json")
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


EARTH_R = 6371008.8


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:

    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(min(1.0, a)))


def local_enu(coords: Sequence[Tuple[float, float]], lat0: float, lon0: float
              ) -> List[Tuple[float, float]]:


    k = math.cos(math.radians(lat0))
    return [((lon - lon0) * math.radians(1.0) * EARTH_R * k,
             (lat - lat0) * math.radians(1.0) * EARTH_R) for lon, lat in coords]


def polygon_area_m2(ring: Sequence[Tuple[float, float]]) -> float:

    if len(ring) < 3:
        return 0.0
    lat0 = sum(p[1] for p in ring) / len(ring)
    lon0 = sum(p[0] for p in ring) / len(ring)
    xy = local_enu(ring, lat0, lon0)
    s = 0.0
    for i in range(len(xy)):
        x1, y1 = xy[i]
        x2, y2 = xy[(i + 1) % len(xy)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def polygon_centroid(ring: Sequence[Tuple[float, float]]) -> Tuple[float, float]:

    if not ring:
        raise ValueError("empty ring")
    if len(ring) < 3:
        return (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))
    lat0 = sum(p[1] for p in ring) / len(ring)
    lon0 = sum(p[0] for p in ring) / len(ring)
    xy = local_enu(ring, lat0, lon0)
    a = cx = cy = 0.0
    for i in range(len(xy)):
        x1, y1 = xy[i]
        x2, y2 = xy[(i + 1) % len(xy)]
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(a) < 1e-12:
        return (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))
    a *= 0.5
    cx /= (6.0 * a)
    cy /= (6.0 * a)
    k = math.cos(math.radians(lat0))
    return (lon0 + math.degrees(cx / (EARTH_R * k)), lat0 + math.degrees(cy / EARTH_R))


def point_in_ring(pt: Tuple[float, float], ring: Sequence[Tuple[float, float]]) -> bool:

    x, y = pt
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-18) + x1
            if x < xin:
                inside = not inside
    return inside


def path_length_m(coords: Sequence[Tuple[float, float]]) -> float:

    return sum(
        haversine_m(coords[i][1], coords[i][0], coords[i + 1][1], coords[i + 1][0])
        for i in range(len(coords) - 1)
    )


def bbox_of(coords: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:

    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return (min(lats), min(lons), max(lats), max(lons))


def in_bbox(lat: float, lon: float, bbox: Tuple[float, float, float, float],
            margin_deg: float = 0.0) -> bool:
    s, w, n, e = bbox
    return (s - margin_deg) <= lat <= (n + margin_deg) and (w - margin_deg) <= lon <= (e + margin_deg)


_FEET = 0.3048


def parse_length_m(raw: Any) -> Optional[float]:


    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    s = str(raw).strip().lower().replace(",", ".")
    if not s:
        return None
    unit = 1.0
    for suf, mult in (("ft", _FEET), ("feet", _FEET), ("'", _FEET), ("m", 1.0), ("meter", 1.0), ("metres", 1.0)):
        if s.endswith(suf):
            s = s[: -len(suf)].strip()
            unit = mult
            break
    try:
        return float(s) * unit
    except ValueError:
        return None


def estimate_building_height(tags: Dict[str, Any], cfg: Config) -> Tuple[float, str, float, Optional[float]]:


    for key in ("height", "building:height"):
        h = parse_length_m(tags.get(key))
        if h is not None and cfg.min_height_m <= h <= cfg.max_plausible_height_m:
            lv = parse_length_m(tags.get("building:levels"))
            return (round(h, 2), "observed_osm", HEIGHT_CONFIDENCE["observed_osm"], lv)


    for key in ("building:levels", "levels"):
        lv = parse_length_m(tags.get(key))
        if lv is not None and 0 < lv <= 80:
            roof_lv = parse_length_m(tags.get("roof:levels")) or 0.0
            h = lv * cfg.level_height_m + roof_lv * cfg.roof_level_height_m
            h = max(cfg.min_height_m, min(h, cfg.max_plausible_height_m))
            return (round(h, 2), "inferred_levels", HEIGHT_CONFIDENCE["inferred_levels"], lv)


    btype = str(tags.get("building", "yes")).lower()
    h = DEFAULT_TYPE_HEIGHTS.get(btype)
    if h is None:
        h = DEFAULT_TYPE_HEIGHTS.get(str(tags.get("amenity", "")).lower(), cfg.fallback_height_m)
    return (round(float(h), 2), "default_estimate", HEIGHT_CONFIDENCE["default_estimate"], None)


__all__ = [name for name in globals() if not name.startswith("__")]
