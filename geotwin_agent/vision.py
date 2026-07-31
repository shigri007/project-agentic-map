from __future__ import annotations

from .navigation import *

def cuda_report() -> Dict[str, Any]:

    try:
        import torch
    except Exception as e:
        return {"torch": None, "error": f"torch not importable: {e}", "cuda_available": False}
    rep: Dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cuda_version": getattr(torch.version, "cuda", None),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"),
        "gpus": [],
    }
    for i in range(rep["device_count"]):
        try:
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            rep["gpus"].append({
                "index": i, "name": p.name,
                "total_GB": round(p.total_memory / 1e9, 1),
                "free_GB": round(free / 1e9, 1),
                "capability": f"{p.major}.{p.minor}",
            })
        except Exception as e:
            rep["gpus"].append({"index": i, "error": str(e)})
    return rep


def resolve_device(requested: str = "cuda:0", allow_cpu_fallback: bool = False,
                   cuda_available: Optional[bool] = None,
                   device_count: Optional[int] = None) -> Tuple[str, str]:


    if cuda_available is None or device_count is None:
        try:
            import torch
            cuda_available = bool(torch.cuda.is_available())
            device_count = int(torch.cuda.device_count()) if cuda_available else 0
        except Exception as e:
            if not allow_cpu_fallback:
                raise RuntimeError(f"torch is not importable ({e}); cannot use "
                                   f"device '{requested}'")
            return ("cpu", f"torch unavailable ({e}) -- using CPU")

    req = (requested or "auto").strip().lower()
    if req in ("auto", ""):
        req = "cuda:0" if cuda_available else "cpu"
    if req.startswith("cpu"):
        return ("cpu", "CPU explicitly requested")
    if not req.startswith("cuda"):
        raise RuntimeError(f"unrecognised device '{requested}' (use 'cuda:0', 'cpu' or 'auto')")

    idx = 0
    if ":" in req:
        try:
            idx = int(req.split(":", 1)[1])
        except ValueError:
            raise RuntimeError(f"bad device index in '{requested}'")
    if not cuda_available:
        msg = (f"device '{requested}' requested but CUDA is not available "
               "(no GPU, or a CPU-only torch build)")
        if allow_cpu_fallback:
            return ("cpu", msg + " -- falling back to CPU (this will be very slow)")
        raise RuntimeError(msg + ". Set allow_cpu_fallback: true in config.yaml to "
                                 "run on CPU anyway.")
    if idx >= device_count:
        msg = f"GPU {idx} requested but only {device_count} GPU(s) are visible"
        if allow_cpu_fallback:
            return ("cuda:0", msg + " -- using cuda:0 instead")
        raise RuntimeError(msg + ". Check CUDA_VISIBLE_DEVICES, or set device: cuda:0.")
    return (f"cuda:{idx}", f"pinned to GPU {idx}")


URBAN_CATEGORIES = [
    "building", "road", "tree", "vegetation", "sidewalk", "vehicle", "car",
    "traffic sign", "pedestrian crossing", "pole", "barrier", "stairs",
    "bus stop", "streetlight", "person",
]


def make_florence(cfg: Config) -> "FlorenceUrbanPerception":

    return FlorenceUrbanPerception(
        cfg.florence_model_path, device=cfg.device,
        allow_download=cfg.florence_allow_download,
        allow_cpu_fallback=cfg.allow_cpu_fallback)


class FlorenceUrbanPerception:


    def __init__(self, model_path: str, device: str = "cuda:0",
                 allow_download: bool = False,
                 allow_cpu_fallback: bool = False) -> None:
        self.model_path = model_path
        self.allow_download = allow_download
        self.allow_cpu_fallback = allow_cpu_fallback
        self._model = None
        self._processor = None
        self._requested_device = device
        self._device: Optional[str] = None
        self._dtype = None
        self._load_error: Optional[str] = None


    @property
    def available(self) -> bool:
        return Path(self.model_path).exists()

    def status(self) -> Dict[str, Any]:
        return {"model_path": self.model_path, "path_exists": self.available,
                "loaded": self._model is not None,
                "requested_device": self._requested_device,
                "resolved_device": self._device or "(not loaded yet)",
                "dtype": str(self._dtype) if self._dtype else None,
                "allow_download": self.allow_download,
                "allow_cpu_fallback": self.allow_cpu_fallback,
                "load_error": self._load_error}

    def load(self) -> bool:
        if self._model is not None:
            return True
        if not self.available:
            self._load_error = (
                f"Florence-2 not found at {self.model_path}. This path is expected to "
                "exist on the Linux server. Visual evidence is therefore unavailable; "
                "the agent will answer from GIS data only.")
            LOG.warning(self._load_error)
            return False
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
        except Exception as e:
            self._load_error = f"torch/transformers not importable: {e}"
            LOG.error(self._load_error)
            return False
        try:
            import torch
            self._device, note = resolve_device(self._requested_device,
                                                self.allow_cpu_fallback)
            LOG.info("Florence-2 device: %s (%s)", self._device, note)


            on_cuda = self._device.startswith("cuda")
            self._dtype = torch.float16 if on_cuda else torch.float32
            if on_cuda:
                torch.cuda.set_device(int(self._device.split(":")[1]))
            t0 = time.time()
            self._processor = AutoProcessor.from_pretrained(
                self.model_path, local_files_only=not self.allow_download, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, local_files_only=not self.allow_download,
                trust_remote_code=True, torch_dtype=self._dtype).to(self._device).eval()


            actual = str(next(self._model.parameters()).device)
            if on_cuda and not actual.startswith("cuda"):
                raise RuntimeError(f"model parameters ended up on {actual}, not {self._device}")
            mem = (torch.cuda.memory_allocated(self._device) / 1e9) if on_cuda else 0.0
            LOG.info("Florence-2 loaded from %s on %s (params on %s, %.2f GB) in %.1fs",
                     self.model_path, self._device, actual, mem, time.time() - t0)
            return True
        except Exception as e:
            self._load_error = f"Florence-2 load failed: {e}"
            LOG.exception(self._load_error)
            self._model = self._processor = None
            return False


    def _run(self, image: Any, task: str, text: str = "") -> Optional[Dict[str, Any]]:
        if not self.load():
            return None
        import torch
        prompt = task + (text or "")
        inputs = self._processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: (v.to(self._device, self._dtype) if v.dtype.is_floating_point
                      else v.to(self._device)) for k, v in inputs.items()}
        with torch.inference_mode():
            ids = self._model.generate(input_ids=inputs["input_ids"],
                                       pixel_values=inputs["pixel_values"],
                                       max_new_tokens=1024, num_beams=3, do_sample=False)
        text_out = self._processor.batch_decode(ids, skip_special_tokens=False)[0]
        return self._processor.post_process_generation(
            text_out, task=task, image_size=(image.width, image.height))

    @staticmethod
    def _unavailable(reason: str) -> Dict[str, Any]:
        return {"available": False, "objects": [], "caption": None, "reason": reason,
                "source": "florence2"}


    def caption_image(self, image: Any, detailed: bool = True) -> Dict[str, Any]:
        task = "<DETAILED_CAPTION>" if detailed else "<CAPTION>"
        out = self._run(image, task)
        if out is None:
            return self._unavailable(self._load_error or "model unavailable")
        return {"available": True, "caption": str(out.get(task, "")).strip(),
                "task": task, "source": "florence2"}

    def detect_objects(self, image: Any) -> Dict[str, Any]:
        out = self._run(image, "<OD>")
        if out is None:
            return self._unavailable(self._load_error or "model unavailable")
        od = out.get("<OD>", {}) or {}
        objs = [{"label": str(l).lower(), "bbox": [round(float(v), 1) for v in b],
                 "confidence": None, "caption": None, "source": "florence2", "task": "<OD>"}
                for l, b in zip(od.get("labels", []), od.get("bboxes", []))]
        return {"available": True, "objects": objs, "source": "florence2"}

    def ground_phrase(self, image: Any, phrase: str) -> Dict[str, Any]:
        out = self._run(image, "<CAPTION_TO_PHRASE_GROUNDING>", phrase)
        if out is None:
            return self._unavailable(self._load_error or "model unavailable")
        g = out.get("<CAPTION_TO_PHRASE_GROUNDING>", {}) or {}
        objs = [{"label": str(l).lower(), "bbox": [round(float(v), 1) for v in b],
                 "confidence": None, "caption": phrase, "source": "florence2",
                 "task": "<CAPTION_TO_PHRASE_GROUNDING>"}
                for l, b in zip(g.get("labels", []), g.get("bboxes", []))]
        return {"available": True, "objects": objs, "phrase": phrase, "source": "florence2"}

    def detect_urban_elements(self, image: Any,
                              categories: Optional[List[str]] = None) -> Dict[str, Any]:


        cats = categories or URBAN_CATEGORIES
        if not self.load():
            return self._unavailable(self._load_error or "model unavailable")
        found: List[Dict[str, Any]] = []
        for c in cats:
            out = self._run(image, "<OPEN_VOCABULARY_DETECTION>", c)
            if not out:
                continue
            r = out.get("<OPEN_VOCABULARY_DETECTION>", {}) or {}
            for l, b in zip(r.get("bboxes_labels", []), r.get("bboxes", [])):
                found.append({"label": str(l).lower(), "bbox": [round(float(v), 1) for v in b],
                              "confidence": None, "caption": None, "source": "florence2",
                              "task": "<OPEN_VOCABULARY_DETECTION>", "queried_as": c})
        return {"available": True, "objects": found, "categories_queried": cats,
                "source": "florence2"}

    def extract_visual_entities(self, image: Any) -> Dict[str, Any]:

        cap = self.caption_image(image)
        det = self.detect_objects(image)
        if not det.get("available"):
            return self._unavailable(det.get("reason", "unavailable"))
        counts: Dict[str, int] = {}
        for o in det["objects"]:
            counts[o["label"]] = counts.get(o["label"], 0) + 1
        return {"available": True, "caption": cap.get("caption"),
                "objects": det["objects"], "label_counts": counts, "source": "florence2"}

    def analyze_selected_region(self, image: Any, region: Sequence[float]) -> Dict[str, Any]:

        try:
            crop = image.crop(tuple(int(v) for v in region))
        except Exception as e:
            return self._unavailable(f"invalid region {region}: {e}")
        out = self.extract_visual_entities(crop)
        out["region"] = list(region)
        return out


def read_image_gps(path: Path) -> Optional[Dict[str, Any]]:


    side = path.with_suffix(".json")
    if side.exists():
        try:
            d = json.loads(side.read_text(encoding="utf-8"))
            if "lat" in d and "lon" in d:
                return {"lat": float(d["lat"]), "lon": float(d["lon"]),
                        "heading": d.get("heading"), "timestamp": d.get("timestamp"),
                        "gps_source": "sidecar_json"}
        except Exception as e:
            LOG.warning("bad sidecar %s: %s", side.name, e)
    try:
        from PIL import Image, ExifTags
    except Exception:
        return None
    try:
        img = Image.open(path)
        exif = img._getexif() or {}
        tagmap = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        gps = tagmap.get("GPSInfo")
        if not gps:
            return None
        g = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}

        def _dms(v, ref, neg):
            d = float(v[0]) + float(v[1]) / 60.0 + float(v[2]) / 3600.0
            return -d if str(ref).upper() == neg else d

        if "GPSLatitude" not in g or "GPSLongitude" not in g:
            return None
        return {"lat": _dms(g["GPSLatitude"], g.get("GPSLatitudeRef", "N"), "S"),
                "lon": _dms(g["GPSLongitude"], g.get("GPSLongitudeRef", "E"), "W"),
                "heading": (float(g["GPSImgDirection"]) if "GPSImgDirection" in g else None),
                "timestamp": str(tagmap.get("DateTimeOriginal") or ""),
                "gps_source": "exif"}
    except Exception as e:
        LOG.debug("EXIF read failed for %s: %s", path.name, e)
        return None


def ground_observation(gt: GeoTools, image_id: str, gps: Dict[str, Any],
                       vision: Dict[str, Any]) -> List[Dict[str, Any]]:


    lat, lon = float(gps["lat"]), float(gps["lon"])
    ctx: Dict[str, Any] = {}
    for ft, key in (("road", "near_road"), ("building", "near_building"),
                    ("vegetation", "near_vegetation"), ("hospital", "near_hospital")):
        res = gt.find_nearest(ft, lat, lon, 1)
        if res["ok"] and res["result"]:
            r = res["result"][0]
            ctx[key] = {"id": r["id"], "name": r.get("name"),
                        "distance_m": r["_distance_m"], "type": r.get("feature_type")}
        else:
            ctx[key] = None
    out = []
    for i, o in enumerate(vision.get("objects", [])):
        out.append({
            "id": f"OBS_{image_id}_{i:03d}",
            "feature_type": "observation",
            "image_id": image_id,
            "object_type": o.get("label"),
            "confidence": o.get("confidence"),
            "bounding_box": o.get("bbox"),
            "caption": vision.get("caption"),
            "centroid": [round(lon, 6), round(lat, 6)],
            "geometry_kind": "point",
            "heading": gps.get("heading"),
            "timestamp": gps.get("timestamp"),
            "linked_map_entity": (ctx.get("near_building") or {}).get("id"),
            "context": ctx,
            "tags": {},
            "provenance": {
                "data_source": "florence2_observation",
                "detector": "Florence-2",
                "model_path": gt.cfg.florence_model_path,
                "gps_source": gps.get("gps_source"),
                "license": "user-supplied imagery",
                "note": "VLM-derived observation, NOT an OSM-mapped feature",
            },
        })
    return out


def ingest_images(gt: GeoTools, image_dir: Path, fp: FlorenceUrbanPerception,
                  cfg: Config, root: Path = HERE) -> Dict[str, Any]:

    try:
        from PIL import Image
    except Exception:
        return {"ok": False, "error": "Pillow is required to read images: pip install pillow"}
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(p for p in image_dir.glob("*") if p.suffix.lower() in exts)
    if not files:
        return {"ok": False, "error": f"no images found in {image_dir}"}
    obs, no_gps, failed = [], [], []
    for p in files:
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:
            failed.append({"file": p.name, "error": str(e)})
            continue
        vision = fp.extract_visual_entities(img)
        if not vision.get("available"):
            return {"ok": False, "error": vision.get("reason", "Florence-2 unavailable"),
                    "hint": "the model path only exists on the Linux server"}
        gps = read_image_gps(p)
        if not gps:
            no_gps.append(p.name)
            continue
        if not in_bbox(gps["lat"], gps["lon"], cfg.bbox, 0.05):
            failed.append({"file": p.name, "error":
                           f"GPS ({gps['lat']:.4f},{gps['lon']:.4f}) is outside the "
                           "active region -- not placed on the map"})
            continue
        obs.extend(ground_observation(gt, p.stem, gps, vision))
    store = load_entities(cfg, root) or {}
    store["observations"] = obs
    store.setdefault("meta", {})["observations_built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    cfg.paths(root)["entities"].write_text(json.dumps(store), encoding="utf-8")
    return {"ok": True, "n_images": len(files), "n_observations": len(obs),
            "images_without_gps": no_gps, "failed": failed}


__all__ = [name for name in globals() if not name.startswith("__")]
