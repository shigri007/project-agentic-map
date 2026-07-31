from __future__ import annotations

from .selftest import *
from .ui import render_app


REQUIREMENTS_TXT = """streamlit>=1.39
pydeck>=0.9
requests>=2.31
pyyaml>=6.0
pillow>=10.0
"""


def cmd_init(cfg: Config, args: argparse.Namespace) -> int:
    force = getattr(args, "force", False)
    written = []
    skipped = []
    cfg_path = _config_path()
    if cfg_path.exists() and not force:
        skipped.append(cfg_path.name)
    else:
        written.append(save_config(cfg).name)
    requirements_path = HERE / "requirements.txt"
    if requirements_path.exists() and not force:
        skipped.append(requirements_path.name)
    else:
        requirements_path.write_text(REQUIREMENTS_TXT, encoding="utf-8")
        written.append(requirements_path.name)
    for directory in ("cache", "logs"):
        (HERE / directory).mkdir(exist_ok=True)
    print(f"wrote:   {', '.join(written) or '(nothing)'}   in  {HERE}")
    if skipped:
        print(f"kept:    {', '.join(skipped)}  (already existed; use `init --force` to regenerate)")
    print("next:  python -m geotwin_agent download && python -m geotwin_agent build")
    return 0


def cmd_download(cfg: Config, args: argparse.Namespace) -> int:
    if args.synthetic:
        LOG.warning("SYNTHETIC MODE -- generating offline test fixtures, NOT real OSM data")
    t0 = time.time()
    raw = download_all(cfg, HERE, force=args.force, synthetic=args.synthetic,
                       layers=args.layers)
    ok = sum(1 for v in raw.values() if v.get("elements"))
    total = sum(len(v.get("elements", [])) for v in raw.values())
    print(f"\n{ok}/{len(raw)} layers available, {total:,} raw OSM elements, "
          f"{time.time()-t0:.1f}s")
    print(f"cache: {cfg.paths(HERE)['raw']}")
    if ok == 0:
        print("\nNothing was retrieved. If you have no network access, run:\n"
              "  python -m geotwin_agent download --synthetic")
        return 1
    print("next:  python -m geotwin_agent build")
    return 0


def cmd_build(cfg: Config, args: argparse.Namespace) -> int:
    store = build_entities(cfg, HERE, force_download=False, synthetic=args.synthetic)
    qr = quality_report(store)
    print("\n" + json.dumps(qr, indent=2))
    if qr["counts"].get("buildings", 0) == 0:
        print("\nNo buildings were produced -- run `download` first.")
        return 1
    print("\nnext:  python -m geotwin_agent selftest   &&   python -m geotwin_agent app")
    return 0


def cmd_info(cfg: Config, args: argparse.Namespace) -> int:
    store = load_entities(cfg, HERE)
    if not store:
        print("No entity store. Run: python -m geotwin_agent download && ... build")
        return 1
    meta = store["meta"]
    print(f"\n{APP_NAME} v{VERSION} -- Stage {STAGE}")
    print(f"region      : {meta.get('region')}  ({meta.get('region_label')})")
    print(f"bbox        : {meta.get('bbox')}")
    print(f"built_at    : {meta.get('built_at')}")
    print(f"synthetic   : {meta.get('synthetic')}")
    print(f"license     : {meta.get('license')}")
    print(f"florence    : {cfg.florence_model_path} "
          f"(present={Path(cfg.florence_model_path).exists()}, "
          f"auto_download={cfg.florence_allow_download})")
    print("\n" + json.dumps(quality_report(store), indent=2))
    return 0


def cmd_selftest(cfg: Config, args: argparse.Namespace) -> int:
    return run_selftest(cfg, HERE)


def _open_agent(cfg: Config, root: Path = HERE) -> "GeoTwinAgent":
    store = load_entities(cfg, root)
    if not store:
        raise RuntimeError("no entity store -- run `download` then `build` first")
    es = EntityStore(store, cfg)
    return GeoTwinAgent(es, cfg, florence=make_florence(cfg), root=root)


def cmd_ask(cfg: Config, args: argparse.Namespace) -> int:
    agent = _open_agent(cfg)
    sel = None
    if args.lat is not None and args.lon is not None:
        sel = {"lat": args.lat, "lon": args.lon, "label": "the selected location"}
    query = " ".join(args.query)
    ans = agent.ask(query, selection=sel)
    print(f"\nQUERY   : {ans.query}")
    print(f"INTENT  : {ans.intent} (confidence {ans.intent_confidence:.2f})")
    print("\nPLAN / OPERATIONS")
    for i, s in enumerate(ans.steps, 1):
        n = (s.result or {}).get("n")
        print(f"  {i}. {'OK ' if s.ok else 'ERR'} {s.tool:<28} {s.why}"
              + (f"  -> {n}" if n is not None else "")
              + (f"  [{s.error}]" if s.error else "") + f"  ({s.ms:.0f} ms)")
    print("\nANSWER")
    print("  " + ans.answer.replace("\n", "\n  "))
    if ans.evidence:
        print("\nEVIDENCE")
        for e in ans.evidence[:8]:
            print("  - " + json.dumps(e, ensure_ascii=False))
    print("\nVERIFICATION")
    for c in ans.verification["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}")
    if args.fluent:
        if not cfg.llm_model_path:
            print("\n[--fluent ignored: set `llm_model_path` in config.yaml]")
        else:
            llm = LocalLLMExplainer(cfg.llm_model_path)
            rew = llm.rewrite(ans)
            print("\nFLUENT REWRITE (phrasing only; rejected if it invents a number)")
            print("  " + (rew.replace("\n", "\n  ") if rew else
                          f"[rejected or unavailable: {llm.error or 'faithfulness gate'}]"))
    print(f"\nSOURCES : {', '.join(ans.sources) or 'none'}")
    print(f"ENTITIES: {len(ans.entities)}   TIME: {ans.elapsed_ms:.0f} ms"
          f"   UNCERTAIN: {ans.uncertain}")
    if args.json:
        print("\n" + json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_benchmark(cfg: Config, args: argparse.Namespace) -> int:
    print("\n=== Islamabad GeoQuery benchmark ===\n")
    out = run_benchmark(cfg, HERE, verbose=True)
    print("\n=== SUMMARY ===")
    s = dict(out["summary"])
    by_cat = s.pop("by_category")
    print(json.dumps(s, indent=2))
    print("\nby category:")
    print(json.dumps(by_cat, indent=2))
    print(f"\nfull results -> {cfg.paths(HERE)['logs'] / 'benchmark_results.json'}")
    return 0


def cmd_florence(cfg: Config, args: argparse.Namespace) -> int:
    print("=== GPU / CUDA ===")
    rep = cuda_report()
    print(json.dumps(rep, indent=2))
    try:
        dev, note = resolve_device(cfg.device, cfg.allow_cpu_fallback)
        print(f"\nconfigured device : {cfg.device}  ->  RESOLVED: {dev}  ({note})")
    except RuntimeError as e:
        print(f"\nDEVICE ERROR: {e}")
        return 1

    print("\n=== Florence-2 ===")
    fl = make_florence(cfg)
    print(json.dumps(fl.status(), indent=2))
    if not fl.available:
        print("\nFlorence-2 is not present at this path on this machine.\n"
              "That path is expected to exist on the Linux server. Stages 1-2 and "
              "5-7 work without it; only visual evidence (Stages 3-4) is disabled.")
        return 1

    if args.load or args.image:
        print("\nloading weights (first load takes 30-90 s)...")
        if not fl.load():
            print(f"LOAD FAILED: {fl._load_error}")
            return 1
        print(json.dumps(fl.status(), indent=2))
    if args.image:
        try:
            from PIL import Image
        except Exception:
            print("pip install pillow")
            return 1
        img = Image.open(args.image).convert("RGB")
        t0 = time.time()
        out = fl.extract_visual_entities(img)
        dt = time.time() - t0
        print(json.dumps(out, indent=2)[:4000])
        print(f"\ninference: {dt:.2f} s on {fl._device}")
        if fl._device and fl._device.startswith("cuda") and dt > 20:
            print("WARNING: that is slow for a GPU -- check `nvidia-smi` for "
                  "another process saturating the card.")
    return 0


def cmd_gpu(cfg: Config, args: argparse.Namespace) -> int:
    print(json.dumps(cuda_report(), indent=2))
    try:
        dev, note = resolve_device(cfg.device, cfg.allow_cpu_fallback)
        print(f"\nconfig device '{cfg.device}' -> {dev}  ({note})")
        return 0
    except RuntimeError as e:
        print(f"\nDEVICE ERROR: {e}")
        return 1


def cmd_ingest_images(cfg: Config, args: argparse.Namespace) -> int:
    agent = _open_agent(cfg)
    res = ingest_images(agent.tools, Path(args.dir), make_florence(cfg), cfg, HERE)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def cmd_app(cfg: Config, args: argparse.Namespace) -> int:
    exe = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("ui.py").resolve())]
    print("launching:", " ".join(exe))
    try:
        return subprocess.call(exe)
    except FileNotFoundError:
        print("streamlit not installed.  pip install streamlit pydeck")
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="geotwin",
        description=f"{APP_NAME} v{VERSION} -- Stage {STAGE}: semantic interactive "
                    "3D digital twin of Islamabad (OpenStreetMap).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="typical run:\n"
               "  python -m geotwin_agent init\n"
               "  python -m geotwin_agent download\n"
               "  python -m geotwin_agent build\n"
               "  python -m geotwin_agent selftest\n"
               "  python -m geotwin_agent app\n")
    ap.add_argument("--config", type=Path, default=None, help="path to config.yaml/.json")
    ap.add_argument("--region", default=None, help="override active_region")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("init", help="write config.yaml and requirements.txt")
    p.add_argument("--force", action="store_true",
                   help="overwrite existing config.yaml and requirements.txt")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("download", help="fetch + cache OSM layers for the active region")
    p.add_argument("--force", action="store_true", help="ignore existing cache")
    p.add_argument("--synthetic", action="store_true",
                   help="offline: generate clearly-labelled mock geometry instead")
    p.add_argument("--layers", nargs="*", default=None, choices=list(LAYER_QUERIES))
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("build", help="normalise cached OSM -> semantic entity tables")
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("selftest", help="run the complete offline verification suite")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("info", help="dataset + provenance statistics")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("ask", help="ask the agent a spatial question from the CLI")
    p.add_argument("query", nargs="+")
    p.add_argument("--lat", type=float, default=None, help="selected point latitude")
    p.add_argument("--lon", type=float, default=None, help="selected point longitude")
    p.add_argument("--json", action="store_true", help="also dump the full trace as JSON")
    p.add_argument("--fluent", action="store_true",
                   help="re-phrase the verified answer with the local LLM in "
                        "config.yaml:llm_model_path (phrasing only)")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("benchmark", help="run the Islamabad GeoQuery benchmark")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("florence", help="GPU report + check/test the local Florence-2 model")
    p.add_argument("--image", default=None, help="optional image to run through it")
    p.add_argument("--load", action="store_true",
                   help="actually load the weights onto the configured device")
    p.set_defaults(func=cmd_florence)

    p = sub.add_parser("gpu", help="print CUDA / GPU diagnostics only")
    p.set_defaults(func=cmd_gpu)

    p = sub.add_parser("ingest-images", help="Florence-2 over a folder -> grounded observations")
    p.add_argument("--dir", required=True, help="folder of (geotagged) images")
    p.set_defaults(func=cmd_ingest_images)

    p = sub.add_parser("app", help="launch the Streamlit 3D twin")
    p.set_defaults(func=cmd_app)

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.region:
        cfg.active_region = args.region
    setup_logging(HERE / cfg.log_dir, args.verbose)

    if not args.cmd:
        ap.print_help()
        return 0
    try:
        return int(args.func(cfg, args))
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except Exception as e:
        LOG.exception("command '%s' failed: %s", args.cmd, e)
        return 1
