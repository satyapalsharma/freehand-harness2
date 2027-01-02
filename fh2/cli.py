"""Unified CLI (`fh2`) for the FreeHand x Harness² Dual-Harness Coding System & Web Studio."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from harness2.core import tree as harness_tree

from . import __version__
from .config import StudioConfig
from .freehand_orchestrator import (
    CarbonBridgeFreeHandBackend,
    FreeHandOrchestrator,
    OpenAICompatibleFreeHandBackend,
    SoloFreeHandBackend,
)
from .graph import GraphRunner, export_graph_json, get_graph_template, load_graph_json
from .orchestrator import FreeHandSessionSpec, prepare_freehand_session, run_freehand_orchestrator
from .quorum import QuorumStore
from .qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from .router import route_task
from .surface import QWEN_CODING_SURFACE, ensure_seed_harness
from .system_one import SystemOneEngine, export_error_state_sft_dataset, export_v5_sft_dataset
from .tunnel import TunnelConfig, _open_url, probe_tunnel


def cmd_connect(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    info = {"ok": True, "models_latency_ms": 0.0}
    if not args.skip_probe:
        info = probe_tunnel(
            args.api_base, args.api_key, args.model, smoke_chat=not args.no_smoke_chat
        )
    cfg = TunnelConfig(
        api_base=args.api_base.rstrip("/"),
        api_key=args.api_key,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        verified_at=time.time(),
        latency_ms=float(info.get("chat_latency_ms") or info.get("models_latency_ms") or 0.0),
    )
    saved = cfg.save(state_dir)
    scfg = StudioConfig.load(state_dir)
    scfg.qwen_api_base = cfg.api_base
    scfg.qwen_api_key = cfg.api_key
    scfg.qwen_model = cfg.model
    scfg.qwen_reasoning_effort = cfg.reasoning_effort
    scfg.save(state_dir)
    ensure_seed_harness(state_dir / "active_harness")
    print(json.dumps({"saved": str(saved), "probe": info}, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = QuorumStore(args.state_dir)
    tree = harness_tree.read_tree(QWEN_CODING_SURFACE, store.active_harness_dir)
    census = harness_tree.validate(QWEN_CODING_SURFACE, tree, allow_subagents=True)
    tunnel_info: dict[str, str] = {"configured": "false"}
    try:
        tcfg = TunnelConfig.load(args.state_dir)
        tunnel_info = {"configured": "true", "api_base": tcfg.api_base, "model": tcfg.model}
    except FileNotFoundError:
        pass

    out = {
        "version": __version__,
        "harness_version": f"v{store.current_version()}",
        "active_harness_dir": str(store.active_harness_dir),
        "quorum_rule": f">{store.min_votes_exclusive} votes ({store.min_votes_exclusive + 1}+ triggers Harness² Probe)",
        "component_census": census,
        "colab_l4_tunnel": tunnel_info,
        "vote_buckets": store.list_buckets(),
    }
    print(json.dumps(out, indent=2))
    return 0


def collect_doctor_report(state_dir: Path | str, *, ping: bool = False) -> dict[str, Any]:
    root = Path(state_dir).resolve()
    store = QuorumStore(root)
    scfg = StudioConfig.load(root)
    tree = harness_tree.read_tree(QWEN_CODING_SURFACE, store.active_harness_dir)
    census = harness_tree.validate(QWEN_CODING_SURFACE, tree, allow_subagents=True)

    git_bin = shutil.which("git") or ""
    git_ver = ""
    if git_bin:
        try:
            proc = subprocess.run([git_bin, "--version"], capture_output=True, text=True, timeout=5)
            git_ver = (proc.stdout or "").strip()
        except Exception:  # noqa: BLE001
            git_ver = "available"

    qwen_ping: dict[str, Any] = {"checked": False}
    s1_ping: dict[str, Any] = {"checked": False}
    if ping:
        try:
            qwen_ping = {
                "checked": True,
                **probe_tunnel(
                    scfg.qwen_api_base,
                    scfg.qwen_api_key,
                    scfg.qwen_model,
                    smoke_chat=False,
                    timeout=6.0,
                ),
            }
        except Exception as exc:  # noqa: BLE001
            qwen_ping = {"checked": True, "ok": False, "error": str(exc)}

        if scfg.system1_url:
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(
                    f"{scfg.system1_url.rstrip('/')}/models",
                    headers={"Accept": "application/json"},
                    method="GET",
                )
                with _open_url(req, timeout=4.0, retries=1) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                models = [m.get("id", "") for m in body.get("data", []) if isinstance(m, dict)]
                s1_ping = {
                    "checked": True,
                    "ok": True,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "models": models,
                }
            except Exception as exc:  # noqa: BLE001
                s1_ping = {
                    "checked": True,
                    "ok": False,
                    "fallback": "heuristic-system1 (<1ms built-in)",
                    "error": str(exc),
                }

    return {
        "ok": True,
        "fh2_version": __version__,
        "python": sys.version.split()[0],
        "git": git_ver or "not found",
        "state_dir": str(root),
        "harness2": {
            "bundled_core": True,
            "active_version": f"v{store.current_version()}",
            "active_dir": str(store.active_harness_dir),
            "files_count": len(tree),
            "census": census,
            "open_vote_buckets": sum(1 for b in store.list_buckets() if b.get("status") == "open"),
            "merged_vote_buckets": sum(1 for b in store.list_buckets() if b.get("status") == "merged"),
        },
        "connections": scfg.to_public_dict(),
        "qwen_ping": qwen_ping,
        "system1_ping": s1_ping,
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report(args.state_dir, ping=args.ping)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    conn = report["connections"]
    h2 = report["harness2"]
    print(f"FreeHand x Harness² (`fh2` v{report['fh2_version']}) — Environment Doctor")
    print("=" * 68)
    print(f"  Python           : {report['python']} (>= 3.11 OK)")
    print(f"  Git              : {report['git']}")
    print(f"  State Dir        : {report['state_dir']}")
    print(f"  Harness² Tree    : {h2['active_version']} ({h2['files_count']} files, bundled Apache-2.0 core OK)")
    print(
        f"  Quorum Buckets   : {h2['open_vote_buckets']} open | {h2['merged_vote_buckets']} merged (>3 votes rule)"
    )
    print(
        f"  Frontier Mode    : {conn['resolved_frontier_provider']} "
        f"(model={conn['resolved_frontier_model']}, key={conn['frontier_api_key_source']})"
    )
    print(f"  Qwen4 Worker     : {conn['qwen_api_base']} (model={conn['qwen_model']})")
    if report["qwen_ping"].get("checked"):
        qp = report["qwen_ping"]
        status_s = f"ONLINE ({qp.get('models_latency_ms')} ms)" if qp.get("ok") else f"OFFLINE ({qp.get('error')})"
        print(f"    -> Live Probe  : {status_s}")
    print(
        f"  LFM3 Watchdog    : {conn['system1_url'] or 'built-in heuristic fallback'} "
        f"(model={conn['system1_model']})"
    )
    if report["system1_ping"].get("checked"):
        sp = report["system1_ping"]
        status_s = (
            f"ONLINE ({sp.get('latency_ms')} ms)"
            if sp.get("ok")
            else f"FALLBACK -> {sp.get('fallback')} ({sp.get('error')})"
        )
        print(f"    -> Live Probe  : {status_s}")
    print("-" * 68)
    print("  Tip: Run `fh2 ui` (or `fh2 --ui`) to open the Localhost Web Studio in your browser.")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    from .web.server import run_ui_server

    return run_ui_server(
        state_dir=Path(args.state_dir),
        host=args.host,
        port=args.port,
        open_browser=not args.no_open,
        strict_port=args.strict_port,
        default_workdir=Path(args.workdir).resolve() if getattr(args, "workdir", None) else None,
    )


def _format_live_event(ev: dict[str, Any]) -> str | None:
    et = ev.get("type", "")
    if et == "session_start":
        return (
            f"[fh2] Session {ev.get('session_id')} started | provider={ev.get('provider')} "
            f"| workdir={ev.get('workdir')}"
        )
    if et == "frontier_action":
        act = ev.get("action")
        pay = ev.get("payload") or {}
        detail = pay.get("title") or pay.get("cmd") or pay.get("feature") or pay.get("summary") or ""
        return f"[FreeHand t{ev.get('turn')}] action={act} {str(detail)[:90]}"
    if et == "worker_start":
        return f"  [Qwen4 {ev.get('chunk_id')}] Starting `{ev.get('title')}` (max_turns={ev.get('max_turns')})"
    if et == "worker_tool":
        ok_tag = "OK" if ev.get("ok") else "ERR"
        return f"    [Qwen4 t{ev.get('turn')}] {ev.get('tool')} -> {ok_tag} ({str(ev.get('args_preview'))[:75]})"
    if et == "watchdog_check" and ev.get("choice") == "wake_freehand_drift":
        return f"    [LFM3 Watchdog] Drift flagged (conf={ev.get('confidence')}): {ev.get('rationale')}"
    if et == "drift_decision":
        return f"    [FreeHand Wakeup] Decision: {json.dumps(ev.get('decision') or {})[:110]}"
    if et == "worker_verify":
        v_tag = "PASS" if ev.get("verified") else f"FAIL (rc={ev.get('exit_code')})"
        return f"  [Verify] `{ev.get('verify_cmd')}` -> {v_tag}"
    if et == "modulator_init":
        return f"  [Modulator] Detected stacks: {', '.join(ev.get('stacks') or [])}"
    if et == "modulator_finish_held":
        return f"  [Modulator · Finish Held] {str((ev.get('refusals') or [''])[0])[:110]}"
    if et == "witness_start":
        return "  [Witness] Running adversarial probes in disposable workspace copy..."
    if et == "witness_done":
        wr = ev.get("result") or {}
        return f"  [Witness] verdict={wr.get('verdict')} reproduced_failure={wr.get('reproduced_failure')}"
    if et == "vote_cast":
        out = ev.get("outcome") or {}
        return f"  [Quorum Vote] {out.get('bucket_key')}: {out.get('vote_count')}/{out.get('quorum_required')}"
    if et == "session_done":
        m = ev.get("meter") or {}
        res = ev.get("result") or {}
        return (
            f"[fh2] Done (ok={res.get('ok')}) | frontier={m.get('frontier_total_tokens')}t "
            f"| qwen={m.get('qwen_total_tokens')}t | saved={m.get('frontier_tokens_saved_pct')}% "
            f"| elapsed={m.get('elapsed_s')}s"
        )
    return None


def cmd_run(args: argparse.Namespace) -> int:
    task_text = (args.task_pos or args.task_opt or "").strip()
    if not task_text:
        print("ERROR: Provide a coding task, e.g. `fh2 run \"Fix bug in parser.py\"`.", file=sys.stderr)
        return 2

    state_dir = Path(args.state_dir)
    store = QuorumStore(state_dir)
    scfg = StudioConfig.load(state_dir)

    if args.solo:
        scfg.frontier_provider = "solo"
    elif args.provider:
        scfg.frontier_provider = args.provider
    if args.api_base:
        scfg.frontier_api_base = args.api_base
    if args.model:
        scfg.frontier_model = args.model
    if args.api_key_env:
        scfg.frontier_api_key_env = args.api_key_env
    if args.qwen_base:
        scfg.qwen_api_base = args.qwen_base
    if args.qwen_model:
        scfg.qwen_model = args.qwen_model
    if args.system1_url is not None:
        scfg.system1_url = args.system1_url

    resolved = scfg.resolve_frontier()
    prov = resolved["provider"]
    if prov == "solo":
        f_backend: Any = SoloFreeHandBackend()
    elif prov == "carbon-bridge":
        f_backend = CarbonBridgeFreeHandBackend(queue_dir=state_dir / "freehand_queue")
    else:
        if not resolved["api_key"]:
            print(
                f"ERROR: Missing Frontier API key ({resolved['api_key_source']}). "
                "Export the key, configure it in `fh2 ui`, or pass `--solo` for $0 local mode.",
                file=sys.stderr,
            )
            return 2
        f_backend = OpenAICompatibleFreeHandBackend(
            resolved["api_base"],
            model=resolved["model"],
            api_key=resolved["api_key"],
        )

    tcfg = scfg.to_tunnel_config()
    worker = QwenCodingWorker(OpenAICompatibleQwenBackend(tcfg), store.active_harness_dir)
    sys1 = SystemOneEngine.from_url(
        scfg.system1_url or None,
        mode=scfg.system1_mode,
        model=scfg.system1_model,
    )

    def _printer(ev: dict[str, Any]) -> None:
        if args.json:
            return
        line = _format_live_event(ev)
        if line:
            print(line, file=sys.stderr, flush=True)

    orch = FreeHandOrchestrator(
        frontier_backend=f_backend,
        worker=worker,
        system_one=sys1,
        quorum_store=store,
        state_dir=state_dir,
        max_orchestrator_turns=args.max_turns,
        event_cb=_printer,
        enable_witness=bool(args.witness),
        modulator_enabled=not bool(args.no_modulator),
    )
    res = orch.run(
        task=task_text,
        workdir=Path(args.workdir).resolve(),
        difficulty=args.difficulty,
        category=args.category,
        default_verify_cmd=args.verify or "",
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(res.summary)
    return 0 if res.ok else 1


def cmd_dispatch(args: argparse.Namespace) -> int:
    files = [f.strip() for f in (args.files or "").split(",") if f.strip()]
    expected = [f.strip() for f in (args.expected_files or "").split(",") if f.strip()]
    workdir = Path(args.workdir).resolve()

    if args.compact:
        from .mcp_server import execute_compact_dispatch

        digest = execute_compact_dispatch(
            state_dir=args.state_dir,
            title=args.title,
            instruction=args.instruction,
            workdir=workdir,
            target_files=files,
            expected_files=expected,
            verify_cmd=args.verify or "",
            difficulty=args.difficulty,
            category=args.category,
            max_turns=args.max_turns if not args.auto_route else None,
            reasoning_effort="" if args.auto_route else args.reasoning_effort,
            require_verify_run=args.require_verify_run,
            archive=not args.no_archive,
            modulator_enabled=not bool(args.no_modulator),
        )
        print(json.dumps(digest, indent=2))
        return 0 if digest.get("ok") else 1

    store = QuorumStore(args.state_dir)
    tcfg = TunnelConfig.load(args.state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg)
    worker = QwenCodingWorker(backend, store.active_harness_dir)

    chunk_id = args.chunk_id or f"chunk-{uuid.uuid4().hex[:8]}"
    effort = args.reasoning_effort
    max_turns = args.max_turns
    max_tokens = None
    schedule = None
    gen_high = 0
    fix_high = 0
    min_eff = "off"
    if args.auto_route:
        prof = route_task(args.instruction, difficulty=args.difficulty, category=args.category)
        effort = prof.reasoning_effort
        max_turns = prof.max_turns_chunk1
        max_tokens = prof.max_tokens
        schedule = prof.reasoning_schedule
        gen_high = prof.gen_high_turns
        fix_high = prof.fix_high_turns
        min_eff = prof.min_reasoning_effort

    scfg = StudioConfig.load(args.state_dir)
    sys1 = SystemOneEngine.from_url(
        scfg.system1_url or None,
        mode=scfg.system1_mode,
        model=scfg.system1_model,
    )

    chunk = CodingChunk(
        chunk_id=chunk_id,
        title=args.title,
        instruction=args.instruction,
        workdir=str(workdir),
        target_files=files,
        verify_cmd=args.verify or "",
        max_turns=max_turns,
        reasoning_effort=effort,
        expected_files=expected,
        require_verify_run=args.require_verify_run,
        max_tokens=max_tokens,
        reasoning_schedule=schedule,
        gen_high_turns=gen_high,
        fix_high_turns=fix_high,
        min_reasoning_effort=min_eff,
        system_one=sys1,
        modulator_enabled=not bool(args.no_modulator),
    )
    if not args.no_archive:
        store.archive_chunk(chunk, workdir)

    res = worker.execute_chunk(chunk)
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.ok else 1


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import run_mcp_stdio_server

    return run_mcp_stdio_server(state_dir=args.state_dir)


def cmd_witness(args: argparse.Namespace) -> int:
    from .witness import run_witness_check

    scfg = StudioConfig.load(args.state_dir)
    tcfg = scfg.to_tunnel_config()
    try:
        tcfg = TunnelConfig.load(args.state_dir)
    except FileNotFoundError:
        pass
    backend = OpenAICompatibleQwenBackend(tcfg)
    wres = run_witness_check(
        workdir=Path(args.workdir).resolve(),
        task=args.task,
        witness_backend=backend,
        verify_cmd=args.verify or "",
        max_turns=args.max_turns,
        allow_clean_tree=args.allow_clean,
    )
    print(json.dumps(wres.to_dict(), indent=2))
    return 0 if wres.ok else 1


def cmd_install_skill(args: argparse.Namespace) -> int:
    from .skill_installer import install_skills

    report = install_skills(
        target=args.target,
        workspace_dir=Path(args.workdir).resolve(),
        write_workspace_mcp=args.with_mcp,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"FreeHand x Harness² (`fh2` v{report['version']}) — Agent Skill Installer")
    print("=" * 68)
    for item in report["installed"]:
        print(f"  [{item['platform']}] ({item['kind']}) -> {item['path']}")
    if report["workspace_mcp_config"]:
        print(f"  [mcp] Wrote `.mcp.json` -> {report['workspace_mcp_config']}")
    print("-" * 68)
    print("  Ready! Antigravity, Claude Code, and OpenAI Codex can now act as the")
    print("  Frontier FreeHand Orchestrator over your local/Colab Qwen4-35B-A3B worker.")
    return 0


def cmd_vote(args: argparse.Namespace) -> int:
    store = QuorumStore(args.state_dir)
    patch_files = json.loads(args.patch_json) if args.patch_json else None
    backend = None
    if not args.offline_probe:
        try:
            tcfg = TunnelConfig.load(args.state_dir)
            backend = OpenAICompatibleQwenBackend(tcfg)
        except FileNotFoundError:
            backend = None

    outcome = store.cast_vote(
        component=args.component,
        feature=args.feature,
        proposal=args.proposal,
        chunk_id=args.chunk_id or "",
        voter_model=args.voter_model,
        patch_files=patch_files,
        worker_backend=backend,
        auto_evolve=not args.no_auto_evolve,
    )
    print(json.dumps(outcome.to_dict(), indent=2))
    return 0


def cmd_orchestrate(args: argparse.Namespace) -> int:
    store = QuorumStore(args.state_dir)  # ensures active_harness + quorum.db exist
    if args.mode == "vendor-freehand":
        spec = FreeHandSessionSpec(
            task=args.task,
            workdir=Path(args.workdir).resolve(),
            state_dir=Path(args.state_dir).resolve(),
            preset=args.preset,
            model=args.model,
            api_base=args.api_base,
            api_key_env=args.api_key_env,
            max_turns=args.max_turns,
            max_cost_usd=args.max_cost_usd,
        )
        if args.dry_run:
            session_dir = prepare_freehand_session(spec)
            print(json.dumps({"prepared_freehand_session": str(session_dir)}, indent=2))
            return 0
        code, session_dir = run_freehand_orchestrator(spec)
        print(json.dumps({"exit_code": code, "session_dir": str(session_dir)}, indent=2))
        return code

    # fh2 v5 (Option A): Low-Interference FreeHand Orchestrator + Local LFM3 Drift Watchdog + Harness² Qwen4
    if args.backend == "carbon-bridge":
        f_backend: Any = CarbonBridgeFreeHandBackend(
            queue_dir=args.queue_dir,
            poll_timeout_s=args.poll_timeout,
        )
    elif args.backend == "solo":
        f_backend = SoloFreeHandBackend()
    else:
        api_base = args.api_base or "https://generativelanguage.googleapis.com/v1beta/openai"
        api_key_env = args.api_key_env or "GEMINI_API_KEY"
        model = args.model or "gemini-4-carbon"
        f_backend = OpenAICompatibleFreeHandBackend(
            api_base,
            model=model,
            api_key_env=api_key_env,
        )

    tcfg = TunnelConfig.load(args.state_dir)
    worker = QwenCodingWorker(OpenAICompatibleQwenBackend(tcfg), store.active_harness_dir)
    sys1 = SystemOneEngine.from_url(
        args.system1_url or None,
        mode=args.system1_mode,
        model=args.system1_model,
    )
    orch = FreeHandOrchestrator(
        frontier_backend=f_backend,
        worker=worker,
        system_one=sys1,
        quorum_store=store,
        state_dir=args.state_dir,
        max_orchestrator_turns=args.max_turns,
    )
    res = orch.run(
        task=args.task,
        workdir=Path(args.workdir).resolve(),
        difficulty=args.difficulty,
        category=args.category,
        default_verify_cmd=args.verify or "",
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.ok else 1


def cmd_graph(args: argparse.Namespace) -> int:
    if args.export_json:
        g = get_graph_template(args.template if args.template != "auto" else "plan_build_verify")
        print(json.dumps(export_graph_json(g), indent=2))
        return 0

    if not args.task:
        print("ERROR: --task is required unless --export-json is set.", file=sys.stderr)
        return 2

    store = QuorumStore(args.state_dir)
    tcfg = TunnelConfig.load(args.state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg)
    worker = QwenCodingWorker(backend, store.active_harness_dir)
    sys1 = SystemOneEngine.from_url(
        args.system1_url or None,
        mode=args.system1_mode,
        model=args.system1_model,
    )
    runner = GraphRunner(worker, sys1, run_reviewer_llm=args.reviewer_llm)

    graph_arg: Any = args.template
    if args.graph_file:
        graph_arg = load_graph_json(json.loads(Path(args.graph_file).read_text(encoding="utf-8")))

    expected = [f.strip() for f in (args.expected_files or "").split(",") if f.strip()] or None
    res = runner.run(
        task=args.task,
        workdir=Path(args.workdir).resolve(),
        graph=graph_arg,
        verify_cmd=args.verify or "",
        difficulty=args.difficulty,
        category=args.category,
        expected_files=expected,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.ok else 1


def cmd_system1(args: argparse.Namespace) -> int:
    if args.s1_cmd == "export-sft":
        report = export_error_state_sft_dataset(args.benchmarks_dir, args.out)
        print(json.dumps(report, indent=2))
        return 0
    if args.s1_cmd == "export-sft-v2":
        report = export_v5_sft_dataset(args.benchmarks_dir, args.state_dir, args.out)
        print(json.dumps(report, indent=2))
        return 0

    sys1 = SystemOneEngine.from_url(
        args.url or None,
        mode=args.mode,
        model=args.model,
        confidence_threshold=args.threshold,
        null_threshold=args.null_threshold,
    )

    if args.s1_cmd == "decide":
        opts = [o.strip() for o in args.options.split(",") if o.strip()]
        res = sys1.decide(state=args.state, question=args.question, options=opts)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.s1_cmd == "extract":
        schema = json.loads(args.schema_json)
        extracted = sys1.extract(state=args.state, schema=schema)
        print(json.dumps({k: v.to_dict() for k, v in extracted.items()}, indent=2))
        return 0

    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fh2",
        description="FreeHand x Harness² — Dual-Harness Coding Agent & Localhost Web Studio",
    )
    p.add_argument("--version", action="version", version=f"fh2 {__version__}")
    p.add_argument("--state-dir", default=".fh2", help="Path to .fh2 state directory")
    p.add_argument(
        "--ui",
        action="store_true",
        help="Launch the Localhost Web Studio in your default browser (`http://127.0.0.1:7860`)",
    )
    p.add_argument("--host", default="127.0.0.1", help="Host for `--ui` mode (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=7860, help="Port for `--ui` mode (default: 7860)")
    p.add_argument("--no-open", action="store_true", help="Do not auto-open browser when starting `--ui`")
    sub = p.add_subparsers(dest="cmd", required=False)

    for ui_name in ("ui", "serve"):
        c_ui = sub.add_parser(
            ui_name,
            help="Start the Localhost Web Studio (`http://127.0.0.1:7860`) and open in browser",
        )
        c_ui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
        c_ui.add_argument("--port", type=int, default=7860, help="Preferred port (default: 7860)")
        c_ui.add_argument("--no-open", action="store_true", help="Do not auto-launch default web browser")
        c_ui.add_argument("--strict-port", action="store_true", help="Fail instead of picking next free port")
        c_ui.add_argument("--workdir", default=".", help="Initial workspace path in Web Studio")
        c_ui.set_defaults(func=cmd_ui)

    c_run = sub.add_parser("run", help="Run a coding task from the CLI with live streaming progress")
    c_run.add_argument("task_pos", nargs="?", default="", help="Coding task description")
    c_run.add_argument("--task", dest="task_opt", default="", help="Coding task description (flag form)")
    c_run.add_argument("--workdir", default=".", help="Target repository / workspace path")
    c_run.add_argument("--verify", default="", help="Verification command (e.g. `pytest -q`)")
    c_run.add_argument(
        "--provider",
        default="",
        choices=("", "auto", "gemini", "openai", "openrouter", "custom", "solo", "carbon-bridge"),
    )
    c_run.add_argument("--solo", action="store_true", help="$0 local mode (Qwen4 + Harness² without Frontier API)")
    c_run.add_argument("--model", default="", help="Override Frontier model ID")
    c_run.add_argument("--api-base", default="", help="Override Frontier OpenAI-compatible API base URL")
    c_run.add_argument("--api-key-env", default="", help="Environment variable holding Frontier API key")
    c_run.add_argument("--qwen-base", default="", help="Override Qwen4 worker API base URL")
    c_run.add_argument("--qwen-model", default="", help="Override Qwen4 worker model ID")
    c_run.add_argument("--system1-url", default=None, help="Override LFM3-1.7B watchdog URL")
    c_run.add_argument("--difficulty", default="medium", choices=("easy", "medium", "hard"))
    c_run.add_argument("--category", default="general")
    c_run.add_argument("--max-turns", type=int, default=12)
    c_run.add_argument("--witness", action="store_true", help="Run adversarial Witness Check in disposable copy before sign-off")
    c_run.add_argument("--no-modulator", action="store_true", help="Disable Modulator runtime stack/checkpoint gates")
    c_run.add_argument("--json", action="store_true", help="Output structured JSON result only")
    c_run.set_defaults(func=cmd_run)

    c_wit = sub.add_parser(
        "witness",
        help="Run standalone Adversarial Witness Check in a disposable workspace copy (exits 1 on reproduced bug)",
    )
    c_wit.add_argument("--workdir", default=".", help="Target Git repository / workspace")
    c_wit.add_argument("--task", required=True, help="Task specification or requirements to probe against")
    c_wit.add_argument("--verify", default="", help="Optional baseline test command")
    c_wit.add_argument("--max-turns", type=int, default=5, help="Witness probe turns budget (default: 5)")
    c_wit.add_argument("--allow-clean", action="store_true", help="Run witness even when git diff is empty")
    c_wit.set_defaults(func=cmd_witness)

    c_doc = sub.add_parser("doctor", help="Check Python, Git, Harness² tree, and model endpoint health")
    c_doc.add_argument("--ping", action="store_true", help="Live-probe Qwen4 and LFM3 endpoints")
    c_doc.add_argument("--json", action="store_true", help="Output JSON diagnostics")
    c_doc.set_defaults(func=cmd_doctor)

    c_sk = sub.add_parser(
        "install-skill",
        help="Install FreeHand x Harness² skill/plugin for Antigravity, Claude Code, and OpenAI Codex",
    )
    c_sk.add_argument(
        "--target",
        default="auto",
        choices=(
            "auto",
            "all",
            "antigravity",
            "antigravity-plugin",
            "claude",
            "codex",
            "agents",
            "workspace",
            "workspace-claude",
        ),
        help="Destination agent platform (default: auto-detect all installed platforms)",
    )
    c_sk.add_argument("--workdir", default=".", help="Workspace path when using --target workspace or --with-mcp")
    c_sk.add_argument("--with-mcp", action="store_true", help="Also register `fh2 mcp` in `<workdir>/.mcp.json`")
    c_sk.add_argument("--json", action="store_true", help="Output JSON install report")
    c_sk.set_defaults(func=cmd_install_skill)

    c_mcp = sub.add_parser("mcp", help="Run zero-dependency stdio MCP server for Antigravity, Claude Code, and Codex")
    c_mcp.set_defaults(func=cmd_mcp)

    c_conn = sub.add_parser("connect", help="Connect to local or Colab Qwen4-35B-A3B endpoint")
    c_conn.add_argument("--api-base", required=True, help="e.g. http://127.0.0.1:18080/v1 or Cloudflare URL")
    c_conn.add_argument("--api-key", default="none", help="Bearer API key (default: none)")
    c_conn.add_argument("--model", default="qwen4-35b-a3b")
    c_conn.add_argument("--reasoning-effort", default="low", choices=("off", "low", "medium", "high"))
    c_conn.add_argument("--skip-probe", action="store_true")
    c_conn.add_argument("--no-smoke-chat", action="store_true")
    c_conn.set_defaults(func=cmd_connect)

    c_stat = sub.add_parser("status", help="Show active Harness² version, c1..c8 census, and votes")
    c_stat.set_defaults(func=cmd_status)

    c_disp = sub.add_parser("dispatch", help="Send a bite-sized coding chunk to Qwen4-35B-A3B")
    c_disp.add_argument("--chunk-id", default="")
    c_disp.add_argument("--title", required=True)
    c_disp.add_argument("--instruction", required=True)
    c_disp.add_argument("--workdir", default=".")
    c_disp.add_argument("--files", default="", help="Comma-separated target relative file paths")
    c_disp.add_argument("--expected-files", default="", help="Comma-separated required deliverable paths")
    c_disp.add_argument("--verify", default="", help="Shell verification command (e.g. pytest -q)")
    c_disp.add_argument("--max-turns", type=int, default=10)
    c_disp.add_argument("--reasoning-effort", default="off", choices=("off", "low", "medium", "high"))
    c_disp.add_argument("--auto-route", action="store_true", help="Auto-select reasoning & turns (fh2 v2)")
    c_disp.add_argument("--difficulty", default="medium", choices=("easy", "medium", "hard"))
    c_disp.add_argument("--category", default="general")
    c_disp.add_argument("--require-verify-run", action="store_true", help="Block stop until run_cmd verifies edits")
    c_disp.add_argument("--no-archive", action="store_true")
    c_disp.add_argument("--no-modulator", action="store_true", help="Disable Modulator runtime stack/checkpoint gates")
    c_disp.add_argument(
        "--compact",
        action="store_true",
        help="Return ~250-token FreeHand digest (recommended for Antigravity / Claude Code / Codex skills)",
    )
    c_disp.set_defaults(func=cmd_dispatch)

    c_vote = sub.add_parser("vote", help="Cast a frontier vote to evolve Qwen4's Harness² tree (>3 votes)")
    c_vote.add_argument(
        "--component",
        required=True,
        help="system_prompt | guardrails | memory | tool_guidance | skills | scripts | subagents | hooks",
    )
    c_vote.add_argument("--feature", required=True, help="Short feature key, e.g. enforce_verify_on_stop")
    c_vote.add_argument("--proposal", required=True, help="Concrete change rationale & specification")
    c_vote.add_argument("--chunk-id", default="", help="Chunk ID that exposed this harness issue")
    c_vote.add_argument("--voter-model", default="gemini-4-carbon")
    c_vote.add_argument("--patch-json", default="", help="Optional JSON dict {rel_path: content}")
    c_vote.add_argument("--offline-probe", action="store_true")
    c_vote.add_argument("--no-auto-evolve", action="store_true")
    c_vote.set_defaults(func=cmd_vote)

    c_orch = sub.add_parser("orchestrate", help="Launch Frontier Orchestrator on Microsoft FreeHand (fh2 v5)")
    c_orch.add_argument("--task", required=True, help="High-level coding task to decompose & solve")
    c_orch.add_argument("--workdir", default=".")
    c_orch.add_argument("--mode", default="freehand-v5", choices=("freehand-v5", "vendor-freehand"))
    c_orch.add_argument("--backend", default="carbon-bridge", choices=("carbon-bridge", "openai-compat", "solo"))
    c_orch.add_argument("--queue-dir", default=".fh2/freehand_queue")
    c_orch.add_argument("--poll-timeout", type=float, default=240.0)
    c_orch.add_argument("--system1-url", default="http://127.0.0.1:18081/v1")
    c_orch.add_argument("--system1-mode", default="auto", choices=("auto", "logprobs", "jev"))
    c_orch.add_argument("--system1-model", default="lfm3-1.7b")
    c_orch.add_argument("--difficulty", default="medium", choices=("easy", "medium", "hard"))
    c_orch.add_argument("--category", default="general")
    c_orch.add_argument("--verify", default="")
    c_orch.add_argument("--preset", default="gemini", choices=("gemini", "openai", "anthropic", "vertex"))
    c_orch.add_argument("--model", default=None, help="Override frontier model (default gemini-4-carbon)")
    c_orch.add_argument("--api-base", default=None)
    c_orch.add_argument("--api-key-env", default=None)
    c_orch.add_argument("--max-turns", type=int, default=12)
    c_orch.add_argument("--max-cost-usd", type=float, default=5.0)
    c_orch.add_argument("--dry-run", action="store_true", help="Prepare vendor FreeHand session without API call")
    c_orch.set_defaults(func=cmd_orchestrate)

    c_graph = sub.add_parser("graph", help="Run or export Andorra-style typed multi-agent graphs (fh2 v4)")
    c_graph.add_argument("--template", default="auto", choices=("auto", "plan_build_verify", "fast_fix"))
    c_graph.add_argument("--graph-file", default="", help="Optional schemaVersion:4 JSON graph file")
    c_graph.add_argument("--task", default="", help="Coding task specification")
    c_graph.add_argument("--workdir", default=".")
    c_graph.add_argument("--verify", default="", help="Shell verification command")
    c_graph.add_argument("--expected-files", default="", help="Comma-separated expected deliverable paths")
    c_graph.add_argument("--difficulty", default="medium", choices=("easy", "medium", "hard"))
    c_graph.add_argument("--category", default="general")
    c_graph.add_argument("--system1-url", default="", help="Local LFM3-1.7B / Jev System-1 endpoint URL")
    c_graph.add_argument("--system1-mode", default="auto", choices=("auto", "logprobs", "jev"))
    c_graph.add_argument("--system1-model", default="lfm3-1.7b")
    c_graph.add_argument("--reviewer-llm", action="store_true", help="Also run read-only LLM review pass")
    c_graph.add_argument("--export-json", action="store_true", help="Print schemaVersion:4 JSON template and exit")
    c_graph.set_defaults(func=cmd_graph)

    c_s1 = sub.add_parser("system1", help="Jev single-pass decisions, Clairic extraction, and SFT dataset export")
    s1_sub = c_s1.add_subparsers(dest="s1_cmd", required=True)

    s1_dec = s1_sub.add_parser("decide", help="Run a single-forward-pass calibrated System-1 decision")
    s1_dec.add_argument("--state", required=True)
    s1_dec.add_argument("--question", required=True)
    s1_dec.add_argument("--options", required=True, help="Comma-separated discrete options")
    s1_dec.add_argument("--url", default="", help="Optional LFM3-1.7B llama-server or /v1/systemone URL")
    s1_dec.add_argument("--mode", default="auto", choices=("auto", "logprobs", "jev"))
    s1_dec.add_argument("--model", default="lfm3-1.7b")
    s1_dec.add_argument("--threshold", type=float, default=0.72)
    s1_dec.add_argument("--null-threshold", type=float, default=0.55)
    s1_dec.set_defaults(func=cmd_system1)

    s1_ext = s1_sub.add_parser("extract", help="Run Clairic-style p_null-gated typed extraction")
    s1_ext.add_argument("--state", required=True)
    s1_ext.add_argument("--schema-json", required=True, help='JSON dict, e.g. \'{"deliverable_paths":"list"}\'')
    s1_ext.add_argument("--url", default="")
    s1_ext.add_argument("--mode", default="auto", choices=("auto", "logprobs", "jev"))
    s1_ext.add_argument("--model", default="lfm3-1.7b")
    s1_ext.add_argument("--threshold", type=float, default=0.72)
    s1_ext.add_argument("--null-threshold", type=float, default=0.55)
    s1_ext.set_defaults(func=cmd_system1)

    s1_sft = s1_sub.add_parser("export-sft", help="Export Jev/Clairic LFM3-1.7B LoRA SFT JSONL from benchmarks/")
    s1_sft.add_argument("--benchmarks-dir", default="benchmarks")
    s1_sft.add_argument("--out", default=".fh2/system1_sft_dataset.jsonl")
    s1_sft.set_defaults(func=cmd_system1)

    s1_sft2 = s1_sub.add_parser("export-sft-v2", help="Export 100-run v5 SFT dataset (TB + SWE-bench + Drift Watchdog)")
    s1_sft2.add_argument("--benchmarks-dir", default="benchmarks")
    s1_sft2.add_argument("--out", default=".fh2/system1_sft_dataset_v2.jsonl")
    s1_sft2.set_defaults(func=cmd_system1)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ui and not args.cmd:
        args.strict_port = False
        args.workdir = "."
        return cmd_ui(args)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
