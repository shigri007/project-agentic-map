# GeoTwin-Agent

**An Agentic Vision-Language System for Interactive Reasoning over a 3D Urban
Digital Twin of Islamabad.**


---

## 1. The problem

Cities are now well mapped, but the map is hard to *ask*. Answering an ordinary
planning question — *"which tall buildings sit near a park but away from major
roads?"* — currently means writing GIS code: load layers, reproject, buffer,
join, filter, rank. That skill barrier keeps the data away from the people who
need it, and it makes every question a small software project.

Four things go wrong when you try to fix this by bolting a chatbot onto a map:

**1. Language models hallucinate geography.** Ask an LLM how far a hospital is
and it will produce a confident, plausible, unverifiable number. It has no
access to the geometry, so it invents one. For a planning decision this is worse
than no answer.

**2. Vision models see, but do not know where.** A VLM can identify trees,
crossings and vehicles in a street photo, yet the detection is just a pixel box.
It has no relationship to the road it was taken on, or to any mapped feature.
Visual understanding and geographic understanding stay in separate worlds.

**3. Digital twins are viewers, not reasoners.** A 3D city model renders
beautifully and answers nothing. You can look at it; you cannot interrogate it.

**4. Estimated data gets presented as measured data.** Most building footprints
carry no height. Pipelines quietly substitute a guess, and downstream every
number looks equally authoritative. In this study area **fewer than 0.1% of
building heights are actually recorded in OpenStreetMap** — the rest must be
inferred or estimated. A system that hides that distinction is misleading, not
helpful.

So the real problem is not "put a chat box on a map". It is: **how do you answer
natural-language questions about a city so that every geographic claim is
computed, checked, attributable, and refusable when the data cannot support it?**

---

## 2. The solution

GeoTwin-Agent is a **grounded agentic framework**: natural language is
decomposed into verifiable spatial and visual operations over a semantic 3D city
model, and each answer carries its evidence, its provenance and its limits.

The central design decision is **the right component for the right task** — and
crucially, *the language layer is not one of the components that touches
geography*:

| Component | Responsibility | Never does |
|---|---|---|
| **Geospatial engine** | distance, buffer, containment, joins, nearest, routing, density | describe images |
| **Florence-2** | captioning, detection, grounding, visual semantics | compute distances |
| **3D engine** | extrusion, highlighting, camera, layer control | decide anything |
| **Agent** | intent → decomposition → tool choice → evidence → explanation | invent facts |

### How each problem above is answered

**No hallucinated geography.** The agent selects among **predefined,
schema-checked tools**; it never generates or executes code from your text.
Every number in every answer was returned by an executed tool over cached OSM
geometry. `validate_args()` rejects a malformed call before it runs, and
`verify()` independently recomputes the constraints afterwards and **deletes
results that fail them**.

**Vision joined to the map.** A Florence-2 detection only becomes a map entity
once it has a location (EXIF GPS or sidecar). It is then linked to its nearest
road, building and mapped vegetation, and stored with
`data_source: florence2_observation` — so a *detected* tree is never silently
merged with an *OSM-mapped* tree. Answers state the two sources separately:
*"Florence-2 detects roadside vegetation… According to the map, this is 80 m
from Jinnah Avenue."*

**A twin you can interrogate.** Ask in the sidebar; the agent plans, executes,
verifies, highlights the results in the 3D scene and frames the camera on them.

**Estimated ≠ observed.** Every building carries `height_source` ∈
`observed_osm` / `inferred_levels` / `default_estimate` plus a confidence.
Colour the map by *provenance* to see measured vs guessed at a glance, and the
agent says so in the answer text rather than burying it.

**It can say "I don't know."** Ungeocodable place, missing DEM, no visual
observations, unparseable question → `"I cannot determine that from the
available data."` plus what is missing and how to fix it. Two benchmark cases
exist purely to test that it refuses instead of inventing.

### The pipeline

```
question
  → intent parsing (rule-based, inspectable)
  → task decomposition into a tool plan
  → GIS / Florence-2 / routing tools
  → intermediate results
  → verification (constraints recomputed independently)
  → map action (highlight, route, camera)
  → grounded explanation with per-result evidence and sources
```

### Implemented stages

| Stage | What it adds |
|---|---|
| 1 | Semantic 3D digital twin from OpenStreetMap (extrusion, layers, click/hover) |
| 2 | Normalised entity tables, spatial index, relations, geospatial tool library |
| 3 | Florence-2 urban perception wrapper (uses your **existing local** model) |
| 4 | Visual observations grounded onto map entities, with provenance |
| 5 | Deterministic natural-language → schema-checked tool translation |
| 6 | Planner–executor agent, verification, grounded explanation, reasoning trace |
| 7 | Routing, terrain susceptibility, Islamabad GeoQuery benchmark |

The contribution is not LLM function calling. It is the complete grounded
framework: language + 3D representation + geospatial reasoning + visual evidence
+ multi-step planning + provenance + verification + interactive visualisation.

---

## 3. Where the reasoning happens

**Not in an LLM.** The reasoning path is deterministic and inspectable:

```
question → IntentParser → planner (_h_* handlers) → GeoTools → verify() → explanation
```

* `IntentParser` (rule-based) fills slots you can read in the trace.
* The planner picks a fixed sequence of **predefined tools** — the agent never
  generates or executes Python from your text.
* `validate_args()` enforces a strict schema on every tool call.
* `GeoTwinAgent.verify()` independently re-computes the constraints and *drops*
  results that fail them.
* The explanation may only cite entities and numbers the tools returned.

A local LLM is **optional** (`llm_model_path` in `config.yaml`) and can only
re-phrase an already-verified answer; the rewrite is rejected if it introduces a
number the tools did not produce. With `llm_model_path: ""` (the default) the
system runs with no LLM at all.

---

## 4. Install

```bash
python -m pip install -r requirements.txt
```

Only `streamlit`, `pydeck`, `requests`, `pyyaml` are required. Geodesy, spatial
indexing and routing are pure Python, so `geopandas` / `osmnx` / `pyproj` are
**not** needed.

## 5. Run

```bash
python geotwin_agent.py init        # write config.yaml, README.md, requirements.txt
python geotwin_agent.py download    # fetch + cache OSM for the pilot region
python geotwin_agent.py build       # normalise raw OSM -> semantic entity tables
python geotwin_agent.py selftest    # 117 programmatic checks, no network needed
python geotwin_agent.py info        # dataset + provenance statistics
python geotwin_agent.py benchmark   # Islamabad GeoQuery benchmark
streamlit run geotwin_agent.py      # launch the interactive 3D twin + agent
```

Ask questions without the UI:

```bash
python geotwin_agent.py ask "Find hospitals within 2 km of F-8 Markaz."
python geotwin_agent.py ask "Describe what is around here." --lat 33.7100 --lon 73.0450
python geotwin_agent.py ask "Show areas containing high building density." --json
```

## 6. GPU

Florence-2 (and the optional LLM) run on the device set in `config.yaml`:

```yaml
device: cuda:0              # pins GPU 0; also accepts "cuda:1", "cpu", "auto"
allow_cpu_fallback: false      # a missing GPU is a HARD ERROR, not a silent slowdown
```

`allow_cpu_fallback: false` is deliberate. A VLM that silently lands on CPU is
~30× slower and looks like a hang, so the system refuses to start instead.

Check the card before loading anything:

```bash
python geotwin_agent.py gpu
```

Then load the weights onto it and time a real inference:

```bash
python geotwin_agent.py florence --load
python geotwin_agent.py florence --image ./images/street1.jpg
```

On load, the wrapper asserts the parameters actually landed on CUDA (`.to()`
silently no-ops for some custom modules) and logs the device, dtype and
allocated GB. Weights are `float16` on GPU, `float32` on CPU.

To pin a different card without editing the config:

```bash
CUDA_VISIBLE_DEVICES=0 python geotwin_agent.py florence --load
```

Note the GIS engine, routing, planner and benchmark are pure Python on CPU and
need no GPU at all — only Stages 3–4 use the card.

## 7. Running on the Linux server

```bash
conda activate geoagent
pip install streamlit pydeck requests pyyaml pillow

python geotwin_agent.py gpu               # confirm CUDA sees GPU 0
python geotwin_agent.py florence --load   # confirm the local model loads onto it
python geotwin_agent.py download
python geotwin_agent.py build
python geotwin_agent.py selftest

streamlit run geotwin_agent.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

Then from your laptop:

```bash
ssh -N -L 8501:localhost:8501 <user>@<server>
```

and open <http://localhost:8501>.

## 8. Florence-2 (Stages 3-4)

Configured but never downloaded:

```
florence_model_path: /2023220040/phd/vlm_ungli/contribution2/florence/florence
florence_allow_download: False
```

Loaded exactly as in your existing code (`AutoProcessor` / `AutoModelForCausalLM`,
`local_files_only=True`, `trust_remote_code=True`). If the path is missing, the
wrapper reports *unavailable* and the agent says visual evidence is unavailable
instead of inventing it.

To attach visual evidence to the map:

```bash
python geotwin_agent.py ingest-images --dir ./images
```

Each image needs a location — EXIF GPS, or a sidecar `photo.json` with
`{"lat": ..., "lon": ..., "heading": ...}`. Detections become
`OBS_*` entities tagged `data_source: florence2_observation`, so a *detected*
tree is never confused with an *OSM-mapped* tree.

No network? A clearly-labelled synthetic fixture keeps the pipeline testable:

```bash
python geotwin_agent.py download --synthetic
python geotwin_agent.py build
streamlit run geotwin_agent.py
```

The UI shows a red banner whenever synthetic data is loaded. Synthetic geometry is
never presented as real Islamabad.

## 9. Study area

Configured in `config.yaml` → `active_region` (currently `islamabad_pilot`):

| region | bbox (S, W, N, E) |
|---|---|
| `islamabad_pilot` | [33.68, 72.97, 33.74, 73.09] |
| `islamabad_extended` | [33.655, 72.93, 33.755, 73.11] |

## 10. Building heights - observed vs estimated

Never conflated. Each building carries `height_source`:

| `height_source` | rule | confidence |
|---|---|---|
| `observed_osm` | explicit `height` / `building:height` tag | 0.95 |
| `inferred_levels` | `building:levels` × 3.0 m (+ roof levels) | 0.7 |
| `default_estimate` | per-building-type default, documented in code | 0.3 |

Set *Colour buildings by → provenance* in the sidebar to see, on the map, which
heights are measured (green), inferred (amber) and merely estimated (grey).

## 10c. Caching

Each semantic layer is fetched with its own Overpass query and cached under
`cache/raw/<layer>_<bbox-hash>.json` (TTL 30 days). The app
**never** queries OSM at launch; it reads `cache/entities_<region>.json`.

## 11. Evaluation

`python geotwin_agent.py selftest` runs 130 checks with no network: geodesy
against analytic references, the height model's provenance rules, the
normalisation pipeline, **the spatial index against brute force**, tool-schema
validation, intent parsing, agent abstention, the verifier catching a planted
violation, routing invariants, GPU device resolution, and Florence-2 graceful
degradation.

`python geotwin_agent.py benchmark` runs the **Islamabad GeoQuery benchmark**
(categories A–H plus abstention). Reference answers are computed by independent
brute-force GIS code that does not use the agent's spatial index, so an index
bug shows up as a benchmark failure. Metrics reported: intent accuracy, tool
selection accuracy, argument accuracy, execution success rate, spatial
precision/recall/F1, verification pass rate, hallucination rate, abstention
rate, and latency. Results are written to `logs/benchmark_results.json`.

Every answered query also appends a full trace to `logs/agent_traces.jsonl`
(query, intent, tool plan, arguments, intermediate counts, timings, evidence,
verification, explanation).

### Measured results (pilot region, real OSM data)

Ingested: **9,215 buildings · 6,335 roads (1,229 km) · 1,347 POIs · 187 parks ·
326 water · 222 vegetation**.

| Metric | Value |
|---|---|
| Intent accuracy | 1.00 |
| Tool-selection accuracy | 1.00 |
| Argument accuracy | 1.00 |
| Spatial precision / recall / F1 | 1.00 / 1.00 / 1.00 |
| Hallucination rate | 0.00 |
| Abstention when required | 1.00 |
| Behavioural checks (routing, abstention) | 1.00 |
| Mean query latency | ~117 ms (CPU only) |

`execution_success_rate` reads 0.93 rather than 1.00 because one benchmark case
*deliberately* fails to geocode ("Karachi Airport", outside the region). That is
the correct behaviour being scored as a failed tool call; the metric is left
honest rather than special-cased.

Reproduce with `python geotwin_agent.py benchmark`.

## 12. Limitations

* **Building heights are mostly modelled, not measured.** In this region only a
  fraction of a percent of footprints carry an OSM `height` tag. Set *Colour
  buildings by → provenance* to see the split; the agent states it in the answer.
* **Absence in OSM is not absence on the ground.** Queries like "roads with no
  crossings" are flagged as mapping-coverage indications.
* **Terrain ≠ flood.** `terrain_susceptibility` reports relative elevation only,
  and refuses to answer at all when no DEM is reachable.
* **Routing is not accessibility.** Kerb/ramp/surface data are unavailable here.
* **Straight-line distance ≠ travel distance**, and the agent says so.

## 13. Where things live in the code

One file, sectioned by number:

| Section | Contents |
|---|---|
| 2 | Config, study-area regions, gazetteer |
| 3 | Geodesy (haversine, shoelace, point-in-polygon) — pure Python |
| 4 | Building-height model and provenance rules |
| 5 | Overpass retrieval, endpoint failover, caching |
| 6 | Normalisation into semantic entity tables |
| 8 | Self-test (130 checks) |
| 10–11 | Entity store, spatial index, relations, geospatial tool library |
| 12 | Routing (graph + Dijkstra) |
| 13 | Terrain susceptibility (DEM) |
| 14 | Florence-2 wrapper, GPU device resolution |
| 15 | Visual-observation grounding |
| 16 | Tool schemas, intent parser, planner, executor, verifier, explainer |
| 17 | Optional LLM paraphraser (phrasing only) |
| 18 | Islamabad GeoQuery benchmark |
| 19 | Streamlit + pydeck UI |

Generated files: `config.yaml`, `cache/raw/*.json` (raw OSM per layer),
`cache/entities_<region>.json` (semantic model), `logs/geotwin.log`,
`logs/agent_traces.jsonl`, `logs/benchmark_results.json`.

Regenerate this README and `requirements.txt` with
`python geotwin_agent.py init --force` (without `--force`, existing files are
left untouched so local edits are never clobbered).

## 14. Data and licence

Geometry and tags © OpenStreetMap contributors, ODbL 1.0 -- (c) OpenStreetMap contributors.
Elevation, when used: SRTM 30 m via api.opentopodata.org.
Imagery is user-supplied; no proprietary street-view data is required.