from __future__ import annotations

from .spatial import *

import heapq


class RoadGraph:
    def __init__(self, es: EntityStore, mode: str = "walk",
                 avoid_classes: Optional[Sequence[str]] = None) -> None:
        self.es = es
        self.mode = mode
        self.avoid = set(avoid_classes or ())
        self.adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float, str]]] = {}
        self._build()

    @staticmethod
    def _node(p: Sequence[float]) -> Tuple[float, float]:


        return (round(float(p[0]), 6), round(float(p[1]), 6))

    def _usable(self, r: Dict[str, Any]) -> bool:
        if r.get("road_class") in self.avoid:
            return False
        if self.mode == "walk":
            return bool(r.get("pedestrian_access"))
        return bool(r.get("vehicle_access"))

    def _build(self) -> None:
        n_edges = 0
        for r in self.es.tables["roads"]:
            if not self._usable(r):
                continue
            path = r.get("path") or []
            for i in range(len(path) - 1):
                a, b = self._node(path[i]), self._node(path[i + 1])
                if a == b:
                    continue
                w = haversine_m(a[1], a[0], b[1], b[0])
                self.adj.setdefault(a, []).append((b, w, r["id"]))
                self.adj.setdefault(b, []).append((a, w, r["id"]))
                n_edges += 1
        LOG.debug("road graph[%s avoid=%s]: %d nodes, %d edges",
                  self.mode, sorted(self.avoid), len(self.adj), n_edges)

    def snap(self, lat: float, lon: float) -> Optional[Tuple[Tuple[float, float], float]]:

        best, bd = None, 1e18
        for nd in self.adj:
            d = (nd[1] - lat) ** 2 + ((nd[0] - lon) * 0.83) ** 2
            if d < bd:
                bd, best = d, nd
        if best is None:
            return None
        return (best, haversine_m(lat, lon, best[1], best[0]))

    def shortest_path(self, src: Tuple[float, float], dst: Tuple[float, float]
                      ) -> Optional[Tuple[List[Tuple[float, float]], float, List[str]]]:
        dist = {src: 0.0}
        prev: Dict[Any, Tuple[Any, str]] = {}
        pq = [(0.0, src)]
        seen = set()
        while pq:
            d, u = heapq.heappop(pq)
            if u in seen:
                continue
            seen.add(u)
            if u == dst:
                break
            for v, w, rid in self.adj.get(u, ()):
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = (u, rid)
                    heapq.heappush(pq, (nd, v))
        if dst not in dist:
            return None
        path, roads, cur = [dst], [], dst
        while cur != src:
            cur, rid = prev[cur]
            path.append(cur)
            roads.append(rid)
        path.reverse()
        roads.reverse()
        return (path, dist[dst], roads)


def route_tool(gt: "GeoTools", from_lat: float, from_lon: float,
               to_lat: float, to_lon: float, mode: str = "walk",
               avoid: Optional[Sequence[str]] = None) -> Dict[str, Any]:

    key = f"{mode}|{','.join(sorted(avoid or ()))}"
    g = gt._graph_cache.get(key)
    if g is None:
        g = RoadGraph(gt.es, mode=mode, avoid_classes=avoid)
        gt._graph_cache[key] = g
    args = {"from": [from_lat, from_lon], "to": [to_lat, to_lon],
            "mode": mode, "avoid": list(avoid or ())}
    if not g.adj:
        return _envelope("route", args, None, "empty road graph", [], ok=False,
                         error=f"no usable {mode} road segments after applying "
                               f"avoid={list(avoid or ())}")
    s, d = g.snap(from_lat, from_lon), g.snap(to_lat, to_lon)
    if not s or not d:
        return _envelope("route", args, None, "cannot snap", [], ok=False,
                         error="could not snap an endpoint onto the road network")
    (snode, sdist), (dnode, ddist) = s, d
    res = g.shortest_path(snode, dnode)
    if res is None:
        return _envelope("route", args, None, "disconnected", [], ok=False,
                         error="origin and destination are not connected in the "
                               f"{mode} network"
                               + (f" when avoiding {list(avoid)}" if avoid else ""))
    path, length_m, road_ids = res
    names, seen = [], set()
    for rid in road_ids:
        r = gt.es.get(rid)
        nm = r.get("name") if r else None
        if nm and nm not in seen:
            seen.add(nm)
            names.append(nm)

    landmarks = []
    for p in path[:: max(1, len(path) // 25)]:
        for r in gt.es.candidates(p[1], p[0], 120, ["pois"]):
            if r.get("name") and r["id"] not in {l["id"] for l in landmarks}:
                landmarks.append({"id": r["id"], "name": r["name"],
                                  "subcategory": r.get("subcategory")})
    speed_mps = 1.35 if mode == "walk" else 8.3
    total = length_m + sdist + ddist
    return _envelope("route", args, {
        "path": [[p[0], p[1]] for p in path],
        "network_length_m": round(length_m, 1),
        "snap_from_m": round(sdist, 1), "snap_to_m": round(ddist, 1),
        "total_length_m": round(total, 1),
        "estimated_minutes": round(total / speed_mps / 60.0, 1),
        "roads_used": names[:15], "n_segments": len(road_ids),
        "landmarks": landmarks[:12], "mode": mode, "avoided": list(avoid or ()),
    }, f"{total/1000:.2f} km {mode} route over {len(road_ids)} segments",
        ["OpenStreetMap road geometry", "Dijkstra shortest path"])


def fetch_elevations(points: List[Tuple[float, float]], cfg: Config,
                     root: Path = HERE) -> Dict[str, Any]:


    if not points:
        return {"ok": False, "error": "no points"}
    cache = cfg.paths(root)["cache"] / "dem_cache.json"
    store: Dict[str, float] = {}
    if cache.exists():
        try:
            store = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            store = {}
    need = [p for p in points if f"{p[0]:.5f},{p[1]:.5f}" not in store]
    if need and _HAS_REQUESTS:
        for i in range(0, len(need), 90):
            chunk = need[i:i + 90]
            loc = "|".join(f"{a:.5f},{b:.5f}" for a, b in chunk)
            try:
                r = requests.get("https://api.opentopodata.org/v1/srtm30m",
                                 params={"locations": loc}, timeout=40,
                                 headers={"User-Agent": f"{APP_NAME}/{VERSION}"})
                r.raise_for_status()
                for pt, res in zip(chunk, r.json().get("results", [])):
                    if res.get("elevation") is not None:
                        store[f"{pt[0]:.5f},{pt[1]:.5f}"] = float(res["elevation"])
                time.sleep(1.1)
            except Exception as e:
                LOG.warning("DEM fetch failed: %s", e)
                break
        try:
            cache.write_text(json.dumps(store), encoding="utf-8")
        except Exception as e:
            LOG.warning("DEM cache write failed: %s", e)
    vals = [store.get(f"{a:.5f},{b:.5f}") for a, b in points]
    got = [v for v in vals if v is not None]
    if not got:
        return {"ok": False, "error":
                "no elevation data available (offline, or the DEM service is "
                "unreachable). Terrain questions cannot be answered."}
    return {"ok": True, "elevations": vals, "n_known": len(got),
            "source": "SRTM 30 m via api.opentopodata.org (cached)"}


def terrain_susceptibility(gt: "GeoTools", lat: float, lon: float, radius_m: float,
                           cfg: Config, root: Path = HERE) -> Dict[str, Any]:


    roads = gt.find_within_radius("road", lat, lon, radius_m)
    rows = roads["result"][:120]
    if not rows:
        return _envelope("terrain_susceptibility", {"lat": lat, "lon": lon}, None,
                         "no roads nearby", [], ok=False, error="no roads within radius")
    pts = [(r["centroid"][1], r["centroid"][0]) for r in rows]
    dem = fetch_elevations(pts, cfg, root)
    if not dem["ok"]:
        return _envelope("terrain_susceptibility", {"lat": lat, "lon": lon}, None,
                         "elevation unavailable", [], ok=False, error=dem["error"])
    known = [(r, e) for r, e in zip(rows, dem["elevations"]) if e is not None]
    elevs = sorted(e for _, e in known)
    out = []
    for r, e in known:
        pct = 100.0 * sum(1 for x in elevs if x < e) / max(1, len(elevs))
        out.append({"id": r["id"], "name": r.get("name"), "road_class": r.get("road_class"),
                    "elevation_m": round(e, 1), "relative_percentile": round(pct, 1),
                    "distance_m": r["_distance_m"],
                    "terrain_position": ("low-lying relative to surroundings" if pct <= 20
                                         else "mid-slope" if pct <= 70 else "elevated")})
    out.sort(key=lambda r: r["relative_percentile"])
    return _envelope("terrain_susceptibility",
                     {"lat": lat, "lon": lon, "radius_m": radius_m}, out,
                     f"{len(out)} roads ranked by relative elevation "
                     f"({elevs[0]:.0f}-{elevs[-1]:.0f} m a.s.l.)",
                     [dem["source"]])


__all__ = [name for name in globals() if not name.startswith("__")]
