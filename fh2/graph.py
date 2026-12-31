"""Andorra-Style Typed Multi-Agent Execution Graph Engine (`fh2 v4`, `schemaVersion: 4`).

Replaces ad-hoc Chunk 1 -> Chunk 2 scripts with explicit, capability-sandboxed typed node graphs:
  - `researcher`  [read_only=True, isolated context] -> explores repo & emits compact brief
  - `builder`     [write, Harness² v10+, update_todos, System-1 bounds guard] -> implements task
  - `test_fixer`  [write, max_attempts=3] -> targeted local repair loop with `pass | escalate` edges
  - `reviewer`    [read_only=True, blind workspace audit + System-1 `[verification]`] -> bounded
                  `revise` loop (max 2x) back to `builder`, or terminal `pass` / `escalate`

Graphs serialize cleanly to/from Andorra-compatible `schemaVersion: 4` JSON.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .critic import audit_workspace_blind, extract_deliverable_candidates
from .qwen_worker import ChunkResult, CodingChunk, QwenCodingWorker
from .system_one import DecisionResult, RoutingDecision, SystemOneEngine

TERMINAL_DONE = "DONE"
TERMINAL_ESCALATE = "ESCALATE"


@dataclass
class NodeCapabilities:
    read_only: bool = False
    allowed_tools: list[str] | None = None
    isolated_context: bool = True


@dataclass
class GraphNode:
    id: str
    role: str  # "researcher" | "builder" | "test_fixer" | "reviewer"
    prompt_template: str
    capabilities: NodeCapabilities = field(default_factory=NodeCapabilities)
    max_turns: int = 8
    max_attempts: int = 1
    reasoning_effort: str = "low"
    require_verify_run: bool = False


@dataclass
class GraphEdge:
    source: str
    outcome: str  # "done" | "pass" | "fail" | "revise" | "escalate" | "*"
    target: str   # node id, "DONE", or "ESCALATE"


@dataclass
class AgentGraph:
    name: str
    description: str
    entry_node: str
    nodes: dict[str, GraphNode]
    edges: list[GraphEdge]
    max_revisions: int = 2
    max_steps: int = 12
    schema_version: int = 4

    def next_target(self, source: str, outcome: str) -> str:
        for edge in self.edges:
            if edge.source == source and edge.outcome == outcome:
                return edge.target
        for edge in self.edges:
            if edge.source == source and edge.outcome == "*":
                return edge.target
        return TERMINAL_ESCALATE if outcome in ("fail", "escalate") else TERMINAL_DONE


@dataclass
class NodeTrace:
    step: int
    node_id: str
    role: str
    attempt: int
    outcome: str
    turns: int
    tool_calls: int
    wall_s: float
    summary: str
    escalate_requested: bool = False
    decision: dict[str, Any] | None = None
    modified_files: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    think_chars: int = 0


@dataclass
class GraphRunResult:
    ok: bool
    status: str  # "pass" | "escalate" | "failed"
    graph_name: str
    routing: dict[str, Any]
    extracted_deliverables: list[str]
    traces: list[NodeTrace]
    revisions_used: int
    total_turns: int
    total_tool_calls: int
    total_wall_s: float
    final_summary: str
    qwen_prompt_tokens: int = 0
    qwen_completion_tokens: int = 0
    qwen_total_tokens: int = 0
    qwen_think_chars: int = 0
    system1_calls: int = 0
    system1_prompt_tokens: int = 0
    system1_completion_tokens: int = 0
    system1_total_tokens: int = 0
    tokens_by_role: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_graph_json(graph: AgentGraph) -> dict[str, Any]:
    """Serialize an `AgentGraph` into Andorra-compatible `schemaVersion: 4` JSON."""
    return {
        "schemaVersion": graph.schema_version,
        "name": graph.name,
        "description": graph.description,
        "entryNode": graph.entry_node,
        "limits": {
            "maxRevisions": graph.max_revisions,
            "maxSteps": graph.max_steps,
        },
        "nodes": [
            {
                "id": node.id,
                "role": node.role,
                "promptTemplate": node.prompt_template,
                "capabilities": {
                    "readOnly": node.capabilities.read_only,
                    "allowedTools": node.capabilities.allowed_tools,
                    "isolatedContext": node.capabilities.isolated_context,
                },
                "maxTurns": node.max_turns,
                "maxAttempts": node.max_attempts,
                "reasoningEffort": node.reasoning_effort,
                "requireVerifyRun": node.require_verify_run,
            }
            for node in graph.nodes.values()
        ],
        "edges": [
            {"from": e.source, "on": e.outcome, "to": e.target}
            for e in graph.edges
        ],
    }


def load_graph_json(data: dict[str, Any]) -> AgentGraph:
    """Deserialize an Andorra-compatible `schemaVersion: 4` JSON dict into an `AgentGraph`."""
    schema_v = int(data.get("schemaVersion") or 4)
    limits = data.get("limits") or {}
    nodes: dict[str, GraphNode] = {}
    for raw_n in data.get("nodes") or []:
        cap_raw = raw_n.get("capabilities") or {}
        node = GraphNode(
            id=str(raw_n["id"]),
            role=str(raw_n.get("role") or raw_n["id"]),
            prompt_template=str(raw_n.get("promptTemplate") or ""),
            capabilities=NodeCapabilities(
                read_only=bool(cap_raw.get("readOnly", False)),
                allowed_tools=list(cap_raw["allowedTools"]) if cap_raw.get("allowedTools") is not None else None,
                isolated_context=bool(cap_raw.get("isolatedContext", True)),
            ),
            max_turns=int(raw_n.get("maxTurns") or 8),
            max_attempts=int(raw_n.get("maxAttempts") or 1),
            reasoning_effort=str(raw_n.get("reasoningEffort") or "low"),
            require_verify_run=bool(raw_n.get("requireVerifyRun", False)),
        )
        nodes[node.id] = node
    edges = [
        GraphEdge(
            source=str(e["from"]),
            outcome=str(e.get("on") or "*"),
            target=str(e["to"]),
        )
        for e in (data.get("edges") or [])
    ]
    return AgentGraph(
        name=str(data.get("name") or "custom"),
        description=str(data.get("description") or ""),
        entry_node=str(data["entryNode"]),
        nodes=nodes,
        edges=edges,
        max_revisions=int(limits.get("maxRevisions") or 2),
        max_steps=int(limits.get("maxSteps") or 12),
        schema_version=schema_v,
    )


def build_plan_build_verify_graph() -> AgentGraph:
    """Standard 4-node Andorra-style graph: Researcher -> Builder -> Test Fixer -> Reviewer."""
    nodes = {
        "researcher": GraphNode(
            id="researcher",
            role="researcher",
            prompt_template=(
                "Inspect the workspace in strict READ-ONLY mode for the task below.\n"
                "Identify relevant existing files, interfaces, constraints, and exact deliverable paths. "
                "Output a concise bullet brief (<= 250 words) for the Builder.\n\n"
                "Task:\n{task}"
            ),
            capabilities=NodeCapabilities(
                read_only=True,
                allowed_tools=["read_file", "run_cmd", "update_todos"],
                isolated_context=True,
            ),
            max_turns=4,
            max_attempts=1,
            reasoning_effort="off",
        ),
        "builder": GraphNode(
            id="builder",
            role="builder",
            prompt_template=(
                "Implement the task cleanly in the workspace. Track your steps with `update_todos`, "
                "write clean code, and verify with `run_cmd` before finishing.\n\n"
                "Task:\n{task}\n\n"
                "Research Brief:\n{research_brief}\n\n"
                "{revision_feedback}"
            ),
            capabilities=NodeCapabilities(
                read_only=False,
                allowed_tools=None,  # Pruned dynamically by System-1 [routing]
                isolated_context=True,
            ),
            max_turns=12,
            max_attempts=1,
            reasoning_effort="low",
            require_verify_run=True,
        ),
        "test_fixer": GraphNode(
            id="test_fixer",
            role="test_fixer",
            prompt_template=(
                "Verification failed after Builder finished. Diagnose the exact error below, fix the root "
                "cause with minimal targeted edits, and re-run verification until exit_code=0.\n\n"
                "Task:\n{task}\n\n"
                "Latest Failure / Audit:\n{failure_context}"
            ),
            capabilities=NodeCapabilities(
                read_only=False,
                allowed_tools=["read_file", "edit_file", "write_file", "run_cmd", "update_todos"],
                isolated_context=True,
            ),
            max_turns=6,
            max_attempts=3,
            reasoning_effort="off",
            require_verify_run=True,
        ),
        "reviewer": GraphNode(
            id="reviewer",
            role="reviewer",
            prompt_template=(
                "You are a STATELESS GOLDFISH AUDITOR (Google Elephant-Goldfish protocol). "
                "You have ZERO memory of how the code was written and MUST NOT assume it is correct.\n"
                "Inspect ONLY the actual deliverables on disk in strict READ-ONLY mode against the Task Spec below.\n"
                "Check: (1) exact output file paths/names, (2) exact output format/headers/sorting/rounding/edge cases, "
                "(3) no syntax errors or leftover scratch files.\n"
                "End your reply with either `GOLDFISH_VERDICT: PASS` or `GOLDFISH_VERDICT: REVISE` followed by "
                "concrete defect bullets.\n\nTask Spec:\n{task}\n\nActual Workspace Snapshot:\n{deliverables_snapshot}"
            ),
            capabilities=NodeCapabilities(
                read_only=True,
                allowed_tools=["read_file", "run_cmd"],
                isolated_context=True,
            ),
            max_turns=2,
            max_attempts=1,
            reasoning_effort="off",
        ),
    }
    edges = [
        GraphEdge("researcher", "done", "builder"),
        GraphEdge("researcher", "fail", "builder"),
        GraphEdge("builder", "pass", "reviewer"),
        GraphEdge("builder", "fail", "test_fixer"),
        GraphEdge("builder", "escalate", TERMINAL_ESCALATE),
        GraphEdge("test_fixer", "pass", "reviewer"),
        GraphEdge("test_fixer", "fail", TERMINAL_ESCALATE),
        GraphEdge("test_fixer", "escalate", TERMINAL_ESCALATE),
        GraphEdge("reviewer", "pass", TERMINAL_DONE),
        GraphEdge("reviewer", "revise", "builder"),
        GraphEdge("reviewer", "escalate", TERMINAL_ESCALATE),
    ]
    return AgentGraph(
        name="plan_build_verify",
        description="Andorra-style read-only Researcher -> Harness² Builder -> bounded Test Fixer -> System-1 Reviewer",
        entry_node="researcher",
        nodes=nodes,
        edges=edges,
        max_revisions=2,
        max_steps=12,
        schema_version=4,
    )


def build_fast_fix_graph() -> AgentGraph:
    """Streamlined 2-node graph (`builder` -> `reviewer`) for Easy / `fast_exec` tasks."""
    full = build_plan_build_verify_graph()
    return AgentGraph(
        name="fast_fix",
        description="Fast 2-node Builder -> System-1 Reviewer graph for low-complexity tasks",
        entry_node="builder",
        nodes={
            "builder": full.nodes["builder"],
            "test_fixer": full.nodes["test_fixer"],
            "reviewer": full.nodes["reviewer"],
        },
        edges=[
            GraphEdge("builder", "pass", "reviewer"),
            GraphEdge("builder", "fail", "test_fixer"),
            GraphEdge("builder", "escalate", TERMINAL_ESCALATE),
            GraphEdge("test_fixer", "pass", "reviewer"),
            GraphEdge("test_fixer", "fail", TERMINAL_ESCALATE),
            GraphEdge("test_fixer", "escalate", TERMINAL_ESCALATE),
            GraphEdge("reviewer", "pass", TERMINAL_DONE),
            GraphEdge("reviewer", "revise", "builder"),
            GraphEdge("reviewer", "escalate", TERMINAL_ESCALATE),
        ],
        max_revisions=2,
        max_steps=8,
        schema_version=4,
    )


def get_graph_template(name: str) -> AgentGraph:
    key = (name or "plan_build_verify").strip().lower()
    if key in ("plan_build_verify", "plan-build-review", "default"):
        return build_plan_build_verify_graph()
    if key in ("fast_fix", "fast-fix", "fast"):
        return build_fast_fix_graph()
    raise ValueError(f"Unknown graph template: {name!r} (choose 'plan_build_verify' or 'fast_fix')")


class GraphRunner:
    """Executes an `AgentGraph` using `QwenCodingWorker` + `SystemOneEngine`."""

    def __init__(
        self,
        worker: QwenCodingWorker,
        system_one: SystemOneEngine | None = None,
        *,
        run_reviewer_llm: bool = False,
    ):
        self.worker = worker
        self.system_one = system_one or SystemOneEngine()
        self.run_reviewer_llm = bool(run_reviewer_llm)

    def _snapshot_files(self, workdir: Path) -> set[str]:
        if not workdir.exists():
            return set()
        out: set[str] = set()
        for p in workdir.rglob("*"):
            if p.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in p.parts):
                out.add(str(p.relative_to(workdir)))
        return out

    def _summarize_deliverables(self, workdir: Path, expected_paths: list[Path], modified: set[str]) -> str:
        lines: list[str] = []
        seen: set[Path] = set()
        for p in expected_paths:
            seen.add(p)
            if p.exists() and p.is_file():
                preview = p.read_text(encoding="utf-8", errors="replace")[:400]
                lines.append(f"FILE {p.name} ({p.stat().st_size} bytes):\n{preview}")
            else:
                lines.append(f"MISSING DELIVERABLE: {p}")
        for rel in sorted(modified):
            p = (workdir / rel).resolve()
            if p in seen or not p.is_file():
                continue
            preview = p.read_text(encoding="utf-8", errors="replace")[:300]
            lines.append(f"MODIFIED {rel} ({p.stat().st_size} bytes):\n{preview}")
        return "\n\n".join(lines) or "(no deliverable files detected)"

    def run(
        self,
        *,
        task: str,
        workdir: Path | str,
        graph: AgentGraph | str = "auto",
        verify_cmd: str = "",
        difficulty: str = "medium",
        category: str = "general",
        expected_files: list[str] | None = None,
    ) -> GraphRunResult:
        t0 = time.perf_counter()
        sys1_start = self.system_one.snapshot_usage()
        wdir = Path(workdir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
        initial_files = self._snapshot_files(wdir)

        # 1. System-1 [routing] + Clairic-style p_null-gated deliverable extraction
        routing: RoutingDecision = self.system_one.decide_routing(
            task,
            difficulty=difficulty,
            category=category,
            initial_files=sorted(initial_files),
        )
        active_graph: AgentGraph
        if isinstance(graph, AgentGraph):
            active_graph = graph
        elif graph == "auto":
            active_graph = get_graph_template(routing.recommended_graph)
        else:
            active_graph = get_graph_template(graph)

        # Combine explicit expected_files + deterministic regex + Clairic p_null extraction
        deliverable_paths: list[Path] = []
        if expected_files:
            for ef in expected_files:
                ep = Path(ef) if Path(ef).is_absolute() else (wdir / ef)
                if ep not in deliverable_paths:
                    deliverable_paths.append(ep)
        else:
            for ep in extract_deliverable_candidates(task, wdir, initial_files=initial_files):
                if ep not in deliverable_paths:
                    deliverable_paths.append(ep)
            clairic_res = self.system_one.extract(
                state=task,
                schema={"deliverable_paths": "list"},
            )
            c_field = clairic_res.get("deliverable_paths")
            if c_field and not c_field.abstained and isinstance(c_field.value, list):
                for raw_p in c_field.value:
                    raw_s = str(raw_p).strip().lstrip("/")
                    if not raw_s or ".." in raw_s or raw_s in initial_files:
                        continue
                    cand = (wdir / raw_s).resolve()
                    if wdir in cand.parents and cand not in deliverable_paths:
                        deliverable_paths.append(cand)

        expected_rel_strs = [
            str(p.relative_to(wdir)) if wdir in p.parents else str(p)
            for p in deliverable_paths
        ]

        # Shared graph execution state
        research_brief = "(not run)"
        revision_feedback = ""
        failure_context = ""
        last_chunk_res: ChunkResult | None = None
        all_modified: set[str] = set()
        traces: list[NodeTrace] = []
        revisions_used = 0
        total_turns = 0
        total_tool_calls = 0
        qwen_prompt_tokens = 0
        qwen_completion_tokens = 0
        qwen_think_chars = 0
        tokens_by_role: dict[str, int] = {}
        final_status = "failed"
        final_summary = ""

        current_id = active_graph.entry_node
        for step in range(1, active_graph.max_steps + 1):
            if current_id == TERMINAL_DONE:
                final_status = "pass"
                break
            if current_id == TERMINAL_ESCALATE:
                final_status = "escalate"
                break
            if current_id not in active_graph.nodes:
                final_status = "failed"
                final_summary = f"Unknown node id {current_id!r} in graph {active_graph.name!r}"
                break

            node = active_graph.nodes[current_id]

            # --------------------------------------------------------------
            # Reviewer node: Blind audit + Verify + System-1 [verification]
            # --------------------------------------------------------------
            if node.role == "reviewer":
                rt0 = time.perf_counter()
                verify_out = last_chunk_res.verify_output if last_chunk_res else ""
                verify_ok = last_chunk_res.verified if last_chunk_res else True
                if verify_cmd and (last_chunk_res is None or last_chunk_res.verify_exit_code is None):
                    vproc = subprocess.run(
                        verify_cmd,
                        shell=True,
                        cwd=str(wdir),
                        capture_output=True,
                        text=True,
                        timeout=90,
                    )
                    verify_ok = vproc.returncode == 0
                    verify_out = f"exit_code={vproc.returncode}\n{((vproc.stdout or '') + (vproc.stderr or '')).strip()[:2000]}"

                audit = audit_workspace_blind(
                    app_dir=wdir,
                    expected_deliverables=deliverable_paths,
                    initial_files=initial_files,
                    trajectory=last_chunk_res.trajectory if last_chunk_res else "",
                    turns=max(total_turns, last_chunk_res.turns if last_chunk_res else 0),
                    difficulty="easy" if revisions_used > 0 else difficulty,
                    hit_max_turns=bool(last_chunk_res and "max_turns" in (last_chunk_res.error or "")),
                )
                findings = list(audit.findings)
                if not verify_ok:
                    findings.append(f"Verification command `{verify_cmd}` failed:\n{verify_out[:600]}")

                reviewer_notes = ""
                rev_turns = 0
                rev_tools = 0
                rev_ptok = 0
                rev_ctok = 0
                rev_think = 0
                deliv_summary = self._summarize_deliverables(wdir, deliverable_paths, all_modified)
                if self.run_reviewer_llm and node.max_turns > 0:
                    # Stateless Goldfish Auditor: receives ONLY task spec + actual files on disk (ZERO builder history!)
                    r_chunk = CodingChunk(
                        chunk_id=f"{active_graph.name}-{node.id}-s{step}",
                        title=f"Goldfish Reviewer Step {step}",
                        instruction=node.prompt_template.format(
                            task=task,
                            research_brief="(isolated: Goldfish sees spec & disk only)",
                            revision_feedback="",
                            failure_context="",
                            deliverables_snapshot=deliv_summary[:3500],
                        ),
                        workdir=str(wdir),
                        max_turns=node.max_turns,
                        reasoning_effort=node.reasoning_effort,
                        allowed_tools=node.capabilities.allowed_tools,
                        read_only=True,
                    )
                    r_res = self.worker.execute_chunk(r_chunk)
                    reviewer_notes = r_res.summary
                    rev_turns = r_res.turns
                    rev_tools = r_res.tool_calls
                    rev_ptok = r_res.prompt_tokens
                    rev_ctok = r_res.completion_tokens
                    rev_think = r_res.think_chars
                    total_turns += rev_turns
                    total_tool_calls += rev_tools
                    qwen_prompt_tokens += rev_ptok
                    qwen_completion_tokens += rev_ctok
                    qwen_think_chars += rev_think
                    tokens_by_role["reviewer"] = tokens_by_role.get("reviewer", 0) + rev_ptok + rev_ctok
                    if "GOLDFISH_VERDICT: REVISE" in reviewer_notes.upper():
                        findings.append(f"Goldfish fresh-eyes audit flagged defects:\n{reviewer_notes[:800]}")

                if reviewer_notes:
                    deliv_summary += f"\n\nGoldfish Fresh-Eyes Notes:\n{reviewer_notes[:800]}"

                vdec: DecisionResult = self.system_one.decide_verification(
                    instruction=task,
                    deliverable_summary=deliv_summary,
                    verify_output=verify_out,
                    audit_findings=findings,
                    revision_count=revisions_used,
                    max_revisions=active_graph.max_revisions,
                )

                # Enforce strict deterministic gate on verify_ok & revision cap
                if not verify_ok and vdec.choice == "pass":
                    outcome = "revise" if revisions_used < active_graph.max_revisions else "escalate"
                elif vdec.choice == "revise" and revisions_used >= active_graph.max_revisions:
                    outcome = "escalate"
                else:
                    outcome = vdec.choice

                if outcome == "revise":
                    revisions_used += 1
                    revision_feedback = (
                        f"## Reviewer Revision #{revisions_used} Feedback\n"
                        + ("\n".join(f"- {f}" for f in findings) or f"- Reviewer requested revision ({vdec.rationale}).")
                    )
                    failure_context = revision_feedback
                elif outcome == "pass":
                    final_summary = (
                        last_chunk_res.summary if last_chunk_res else "Verified and passed review."
                    )
                else:
                    final_summary = (
                        f"Escalated by Reviewer after {revisions_used} revision(s): "
                        + ("; ".join(findings[:3]) or vdec.rationale)
                    )

                traces.append(
                    NodeTrace(
                        step=step,
                        node_id=node.id,
                        role=node.role,
                        attempt=1,
                        outcome=outcome,
                        turns=rev_turns,
                        tool_calls=rev_tools,
                        wall_s=round(time.perf_counter() - rt0, 2),
                        summary=final_summary or f"Reviewer decision: {outcome}",
                        escalate_requested=(outcome == "escalate"),
                        decision=vdec.to_dict(),
                        prompt_tokens=rev_ptok,
                        completion_tokens=rev_ctok,
                        think_chars=rev_think,
                    )
                )
                current_id = active_graph.next_target(node.id, outcome)
                continue

            # --------------------------------------------------------------
            # Worker-backed nodes (`researcher`, `builder`, `test_fixer`)
            # --------------------------------------------------------------
            node_outcome = "fail"
            for attempt in range(1, max(1, node.max_attempts) + 1):
                rendered = node.prompt_template.format(
                    task=task,
                    research_brief=research_brief,
                    revision_feedback=revision_feedback,
                    failure_context=failure_context,
                ).strip()

                eff = node.reasoning_effort
                max_t = node.max_turns
                max_tok = None
                sched = None
                allowed = node.capabilities.allowed_tools
                if node.role == "builder":
                    eff = routing.reasoning_effort
                    max_t = min(node.max_turns, routing.max_turns)
                    max_tok = routing.max_tokens
                    sched = routing.reasoning_schedule
                    if allowed is None:
                        allowed = list(routing.allowed_tools)

                chunk = CodingChunk(
                    chunk_id=f"{active_graph.name}-{node.id}-s{step}-a{attempt}",
                    title=f"{node.role.title()} (step {step}, attempt {attempt})",
                    instruction=rendered,
                    workdir=str(wdir),
                    verify_cmd=verify_cmd if node.role in ("builder", "test_fixer") else "",
                    max_turns=max_t,
                    reasoning_effort=eff,
                    expected_files=expected_rel_strs if node.role in ("builder", "test_fixer") else [],
                    require_verify_run=node.require_verify_run,
                    max_tokens=max_tok,
                    reasoning_schedule=sched,
                    allowed_tools=allowed,
                    read_only=node.capabilities.read_only,
                    system_one=self.system_one if node.role in ("builder", "test_fixer") else None,
                    gen_high_turns=routing.gen_high_turns if node.role == "builder" else 0,
                    fix_high_turns=routing.fix_high_turns if node.role in ("builder", "test_fixer") else 0,
                    min_reasoning_effort=routing.min_reasoning_effort if node.role in ("builder", "test_fixer") else "off",
                )
                res = self.worker.execute_chunk(chunk)
                total_turns += res.turns
                total_tool_calls += res.tool_calls
                qwen_prompt_tokens += res.prompt_tokens
                qwen_completion_tokens += res.completion_tokens
                qwen_think_chars += res.think_chars
                tokens_by_role[node.role] = tokens_by_role.get(node.role, 0) + res.prompt_tokens + res.completion_tokens
                all_modified.update(res.modified_files)
                last_chunk_res = res

                if node.role == "researcher":
                    research_brief = res.summary[:1500] or "(empty research brief)"
                    node_outcome = "done" if not res.error else "fail"
                elif res.escalate_requested:
                    node_outcome = "escalate"
                    failure_context = res.error or res.summary
                    final_summary = res.error or res.summary
                elif res.ok:
                    node_outcome = "pass"
                    final_summary = res.summary
                else:
                    # Run System-1 [recovery] on failure to detect unrecoverable tunnel outages
                    err_blob = f"{res.error}\n{res.verify_output}".strip()
                    rdec = self.system_one.decide_recovery(err_blob)
                    if rdec.choice == "tunnel_down" and not rdec.deferred:
                        node_outcome = "escalate"
                        failure_context = f"tunnel_down: {err_blob[:600]}"
                        final_summary = failure_context
                    else:
                        node_outcome = "fail"
                        failure_context = err_blob[:1500] or res.summary[:800]
                        final_summary = failure_context

                traces.append(
                    NodeTrace(
                        step=step,
                        node_id=node.id,
                        role=node.role,
                        attempt=attempt,
                        outcome=node_outcome,
                        turns=res.turns,
                        tool_calls=res.tool_calls,
                        wall_s=res.wall_s,
                        summary=res.summary[:600],
                        escalate_requested=res.escalate_requested,
                        modified_files=res.modified_files,
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                        think_chars=res.think_chars,
                    )
                )
                if node_outcome in ("done", "pass", "escalate"):
                    break

            current_id = active_graph.next_target(node.id, node_outcome)
        else:
            if final_status == "failed":
                final_status = "escalate"
                final_summary = f"Graph `{active_graph.name}` reached max_steps ({active_graph.max_steps})."

        sys1_end = self.system_one.snapshot_usage()
        s1_calls = max(0, sys1_end["calls"] - sys1_start["calls"])
        s1_ptok = max(0, sys1_end["prompt_tokens"] - sys1_start["prompt_tokens"])
        s1_ctok = max(0, sys1_end["completion_tokens"] - sys1_start["completion_tokens"])
        return GraphRunResult(
            ok=(final_status == "pass"),
            status=final_status,
            graph_name=active_graph.name,
            routing=routing.to_dict(),
            extracted_deliverables=expected_rel_strs,
            traces=traces,
            revisions_used=revisions_used,
            total_turns=total_turns,
            total_tool_calls=total_tool_calls,
            total_wall_s=round(time.perf_counter() - t0, 2),
            final_summary=final_summary,
            qwen_prompt_tokens=qwen_prompt_tokens,
            qwen_completion_tokens=qwen_completion_tokens,
            qwen_total_tokens=qwen_prompt_tokens + qwen_completion_tokens,
            qwen_think_chars=qwen_think_chars,
            system1_calls=s1_calls,
            system1_prompt_tokens=s1_ptok,
            system1_completion_tokens=s1_ctok,
            system1_total_tokens=s1_ptok + s1_ctok,
            tokens_by_role=tokens_by_role,
        )
