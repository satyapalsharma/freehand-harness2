"""Event-Driven Runtime Modulator for `fh2 v1.2` (inspired by Apache-2.0 `PathGuided/modulator`).

Implements empirical zero-upfront-token runtime guards for workhorse coding models (`Qwen4-35B-A3B`):
  1. Auto-Detected Stack Packs (`python-pytest`, `python-mypy`, `typescript`, `rust`, `go`, `django`)
     + optional repository team overrides (`.fh2/modulator_pack.json` or `.modulator/pack.json`),
     preserving `team > stack > universal` precedence and 100% prompt-cache prefix stability.
  2. `missing-path` (`{nearby}` sibling listing on `read_file` / `edit_file` misses — saves 1 turn).
  3. `recover-truncated-write` (exact opening-line unclosed bracket/string/block detection for
     `.json`, `.py`, `.ts`, `.js`, `.mjs`, `.rs`, `.go`, `.c`, `.cpp`, `.java` <= 256 KiB).
  4. `pytest-empty-selection` (`collected 0 items` / `no tests ran` detector so 0-test runs never
     masquerade as verified passes).
  5. `green-checkpoint` (normalized test-command regression memory across turns: holds finish if an
     earlier passing test command failed on its latest run).
  6. `diff-hygiene` (holds finish on merge-conflict markers `<<<<<<<`, `.only` focused test locks,
     or leftover `.orig` / `.rej` / `.bak` artifacts in session-touched files).
  7. `use-edit-tools` (gentle reminder when shell `sed -i` / heredocs mutate workspace source files).

Every reminder and finish refusal enforces strict `max_doses = 1` per check and exception-aware
wording so pre-existing broken suites or intentional tasks never trap the worker in an infinite loop.
"""

from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_TRUNCATION_CHECK_BYTES = 256 * 1024

BRACE_LANG_EXTS = frozenset(
    {".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".rs", ".go", ".c", ".h", ".cpp", ".hpp", ".java"}
)

PYTEST_EMPTY_RE = re.compile(
    r"(?:collected\s+0\s+items|no\s+tests\s+ran\s+in\s+[0-9.]+s|0\s+selected\b)",
    re.IGNORECASE,
)

FOCUSED_TEST_RE = re.compile(r"^\+\s*(?:it|describe|test)\.only\s*\(|^\+\s*(?:fit|fdescribe)\s*\(")
CONFLICT_MARKER_RE = re.compile(r"^\+(?:<{7}|>{7})(?:\s|$)")

SHELL_SOURCE_WRITE_RE = re.compile(
    r"(?:\bsed\s+[^\n]*-i\b|\bperl\s+[^\n]*-p?i\b|\bcat\s*<<[^\n]*>\s*(?!/tmp/)[A-Za-z0-9_./\-]+)"
)


def format_missing_path_error(workdir: Path, rel_path: str, *, max_entries: int = 18) -> str:
    """Return a missing-file error enriched with `{nearby}` entries from the nearest existing parent."""
    base_msg = f"ERROR: file not found: {rel_path}"
    root = workdir.resolve()
    raw_target = (root / str(rel_path).lstrip("/")).resolve()
    if raw_target != root and root not in raw_target.parents:
        return base_msg

    cur = raw_target.parent
    while cur != root and not cur.is_dir():
        if root not in cur.parents:
            return base_msg
        cur = cur.parent

    if not cur.is_dir():
        return base_msg

    try:
        entries = sorted(
            (f"{p.name}/" if p.is_dir() else p.name)
            for p in cur.iterdir()
            if not p.name.startswith(".") and p.name != "__pycache__"
        )[:max_entries]
    except OSError:
        return base_msg

    if not entries:
        return base_msg
    rel_dir = "." if cur == root else str(cur.relative_to(root))
    return (
        f"{base_msg}\n"
        f"[MODULATOR · missing-path] Nearby entries in `{rel_dir}`: {', '.join(entries)}"
    )


def check_truncated_write(rel_path: str, content: str) -> str | None:
    """Inspect newly written/edited text (<=256 KiB) for EOF truncation and report opening line."""
    raw_bytes = len(content.encode("utf-8", errors="replace"))
    if raw_bytes == 0 or raw_bytes > MAX_TRUNCATION_CHECK_BYTES:
        return None

    suffix = Path(rel_path).suffix.lower()

    if suffix == ".json":
        stripped = content.lstrip("\ufeff").strip()
        if not stripped:
            return f"[MODULATOR · recover-truncated-write] `{rel_path}` is empty and not valid JSON."
        try:
            json.loads(stripped)
            return None
        except json.JSONDecodeError as exc:
            # Allow JSONC comments / trailing commas without false alarms
            if "//" in stripped or "/*" in stripped or re.search(r",\s*[}\]]", stripped):
                return None
            return (
                f"[MODULATOR · recover-truncated-write] `{rel_path}` is invalid/truncated JSON "
                f"(line {exc.lineno}, col {exc.colno}: {exc.msg}). Rewrite the complete JSON file."
            )

    if suffix in (".py", ".pyi"):
        return _check_python_truncation(rel_path, content)

    if suffix in BRACE_LANG_EXTS:
        return _check_brace_lang_truncation(rel_path, content)

    return None


def _check_python_truncation(rel_path: str, content: str) -> str | None:
    # 1. Check unclosed brackets or triple-quoted strings via Python's stdlib tokenizer
    open_stack: list[tuple[str, int]] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(content).readline):
            if tok.type == tokenize.OP:
                if tok.string in pairs:
                    open_stack.append((tok.string, tok.start[0]))
                elif tok.string in closers:
                    if open_stack and open_stack[-1][0] == closers[tok.string]:
                        open_stack.pop()
    except tokenize.TokenError as exc:
        msg, (lineno, _) = exc.args
        return (
            f"[MODULATOR · recover-truncated-write] `{rel_path}` appears cut off at EOF "
            f"({msg} starting at line {lineno}). Complete the unfinished block via `edit_file` or `write_file`."
        )

    if open_stack:
        opener, lineno = open_stack[-1]
        return (
            f"[MODULATOR · recover-truncated-write] `{rel_path}` ends with an unclosed `{opener}` "
            f"opened at line {lineno}. Complete the file via `edit_file` or `write_file`."
        )

    # 2. Check dangling block header at EOF (e.g. `def foo():` with no body)
    non_empty = [
        (idx + 1, ln)
        for idx, ln in enumerate(content.splitlines())
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if non_empty:
        last_ln_no, last_ln = non_empty[-1]
        if re.match(
            r"^\s*(?:async\s+def|def|class|if|elif|else|for|async\s+for|while|try|except|finally|with|async\s+with)\b.*:\s*$",
            last_ln,
        ):
            try:
                ast.parse(content)
            except SyntaxError:
                return (
                    f"[MODULATOR · recover-truncated-write] `{rel_path}` ends mid-block after "
                    f"`{last_ln.strip()}` on line {last_ln_no} with no body. Complete the function/block."
                )
    return None


def _check_brace_lang_truncation(rel_path: str, content: str) -> str | None:
    """Single-pass bracket/string/comment scanner for JS/TS/Rust/Go/C/C++/Java (excludes JSX/TSX)."""
    stack: list[tuple[str, int]] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}

    i = 0
    n = len(content)
    line = 1
    in_str: str | None = None
    str_line = 1
    in_block_comment = False
    comment_line = 1

    while i < n:
        ch = content[i]
        nxt = content[i + 1] if i + 1 < n else ""

        if ch == "\n":
            line += 1
            if in_str in ('"', "'"):
                # Unescaped newline inside single-line quote -> likely syntax error, reset to avoid cascade
                in_str = None
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_str is not None:
            if ch == "\\":
                if i + 1 < n and content[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        # Line comment
        if ch == "/" and nxt == "/":
            nl = content.find("\n", i + 2)
            if nl == -1:
                break
            i = nl
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            in_block_comment = True
            comment_line = line
            i += 2
            continue

        # Strings (skip Rust lifetime `'a` so `'a` isn't misread as an unclosed char literal!)
        if ch in ('"', "`"):
            in_str = ch
            str_line = line
            i += 1
            continue
        if ch == "'":
            if Path(rel_path).suffix.lower() == ".rs":
                # In Rust, char literal is `'x'` or `'\n'`, whereas `'ident` is a lifetime
                if i + 2 < n and content[i + 1] != "\\" and content[i + 2] != "'":
                    i += 1
                    continue
            in_str = "'"
            str_line = line
            i += 1
            continue

        if ch in pairs:
            stack.append((ch, line))
        elif ch in closers:
            if stack and stack[-1][0] == closers[ch]:
                stack.pop()
            else:
                # Mismatched closer (or regex literal edge case) -> bail conservatively without false alarm
                return None
        i += 1

    if in_block_comment:
        return (
            f"[MODULATOR · recover-truncated-write] `{rel_path}` ends inside an unclosed `/*` "
            f"comment opened at line {comment_line}. Complete the file."
        )
    if in_str == "`":
        return (
            f"[MODULATOR · recover-truncated-write] `{rel_path}` ends inside an unclosed template "
            f"string opened at line {str_line}. Complete the file."
        )
    if stack:
        opener, open_ln = stack[-1]
        return (
            f"[MODULATOR · recover-truncated-write] `{rel_path}` appears cut off at EOF "
            f"(unclosed `{opener}` opened at line {open_ln}). Complete the file via `edit_file` or `write_file`."
        )
    return None


def detect_workspace_stacks(workdir: Path) -> list[str]:
    """Auto-detect active stack packs from workspace manifest files (0 prompt tokens)."""
    stacks: list[str] = []
    if not workdir.is_dir():
        return stacks

    pyproject = workdir / "pyproject.toml"
    py_txt = pyproject.read_text(encoding="utf-8", errors="replace") if pyproject.is_file() else ""
    setup_cfg = workdir / "setup.cfg"
    sc_txt = setup_cfg.read_text(encoding="utf-8", errors="replace") if setup_cfg.is_file() else ""

    if (
        (workdir / "pytest.ini").is_file()
        or (workdir / "conftest.py").is_file()
        or (workdir / "tox.ini").is_file()
        or "pytest" in py_txt.lower()
        or "tool:pytest" in sc_txt.lower()
        or (workdir / "tests").is_dir()
    ):
        stacks.append("python-pytest")

    if (workdir / "mypy.ini").is_file() or (workdir / ".mypy.ini").is_file() or "[tool.mypy]" in py_txt:
        stacks.append("python-mypy")

    if (workdir / "manage.py").is_file():
        stacks.append("django")

    if (workdir / "tsconfig.json").is_file():
        stacks.append("typescript")

    if (workdir / "Cargo.toml").is_file():
        stacks.append("rust")

    if (workdir / "go.mod").is_file():
        stacks.append("go")

    return stacks


def normalize_test_command(command: str) -> str | None:
    """Canonicalize recognizable test/typecheck commands so equivalent runners share one checkpoint."""
    cmd = (command or "").strip()
    if not cmd or "; echo" in cmd or "|| true" in cmd:
        return None
    # Strip harmless leading env/timeout wrappers and trailing cat/tail pipes
    cmd = re.sub(r"^(?:timeout\s+\S+\s+|time\s+|(?:[A-Z_][A-Z0-9_]*=\S+\s+)+)+", "", cmd).strip()
    cmd = re.sub(r"\s*\|\s*(?:tail|cat)\b.*$", "", cmd).strip()
    cmd = re.sub(r"\s+2>&1\s*$", "", cmd).strip()

    # Canonicalize pytest launchers: `uv run pytest ...`, `python3 -m pytest ...`, `.venv/bin/pytest ...`
    m_py = re.match(
        r"^(?:(?:uv|poetry|pdm|pipenv)\s+run\s+)?(?:(?:\S*/)?python3?\s+-m\s+pytest|(?:\S*/)?pytest)\b(.*)$",
        cmd,
    )
    if m_py:
        rest = " ".join(m_py.group(1).split())
        if any(flag in rest for flag in ("--collect-only", "--co", "--help", "-h", "--version")):
            return None
        return f"pytest {rest}".strip()

    for prefix in (
        "npx tsc",
        "tsc",
        "pnpm typecheck",
        "npm run typecheck",
        "yarn typecheck",
        "cargo check",
        "cargo test",
        "cargo clippy",
        "go test",
        "go vet",
        "mypy",
        "uv run mypy",
        "npm test",
        "pnpm test",
        "vitest run",
        "npx vitest run",
    ):
        if cmd == prefix or cmd.startswith(prefix + " "):
            norm = " ".join(cmd.split())
            if norm.startswith("npx tsc"):
                norm = "tsc" + norm[len("npx tsc") :]
            if norm.startswith("uv run mypy"):
                norm = "mypy" + norm[len("uv run mypy") :]
            return norm
    return None


def load_team_overrides(workdir: Path) -> dict[str, Any]:
    """Load optional repo-local `.fh2/modulator_pack.json` or `.modulator/pack.json` overrides."""
    for rel in (".fh2/modulator_pack.json", ".modulator/pack.json"):
        p = workdir / rel
        if p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    return doc
            except json.JSONDecodeError:
                continue
    return {}


@dataclass
class CheckRecord:
    raw_cmd: str
    ever_passed: bool = False
    last_passed: bool = False
    fail_streak: int = 0


@dataclass
class ModulatorSession:
    """Per-chunk stateful Modulator engine tracking checkpoints, stack obligations, and `max_doses`."""

    workdir: Path
    enabled: bool = True
    stacks: list[str] = field(default_factory=list)
    disabled_rules: set[str] = field(default_factory=set)
    doses_used: dict[str, int] = field(default_factory=dict)
    checkpoints: dict[str, CheckRecord] = field(default_factory=dict)
    open_stack_obligations: dict[str, str] = field(default_factory=dict)  # stack_rule_id -> hint
    events_log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def for_workspace(cls, workdir: Path, *, enabled: bool = True) -> ModulatorSession:
        wd = workdir.resolve()
        if not enabled:
            return cls(workdir=wd, enabled=False)
        team = load_team_overrides(wd)
        disabled = set(str(x) for x in (team.get("disabled_rules") or []))
        stacks = detect_workspace_stacks(wd)
        return cls(workdir=wd, enabled=True, stacks=stacks, disabled_rules=disabled)

    def _can_fire(self, rule_id: str, max_doses: int = 1) -> bool:
        if not self.enabled or rule_id in self.disabled_rules:
            return False
        return self.doses_used.get(rule_id, 0) < max_doses

    def _consume(self, rule_id: str, action: str, detail: str) -> None:
        self.doses_used[rule_id] = self.doses_used.get(rule_id, 0) + 1
        self.events_log.append({"rule_id": rule_id, "action": action, "detail": detail[:240]})

    def on_file_written(self, rel_path: str, content: str) -> list[str]:
        """Run `tool_result` detectors after `edit_file` or `write_file`."""
        if not self.enabled:
            return []
        notes: list[str] = []

        # 1. Universal `recover-truncated-write` (can fire up to 2 times per file)
        trunc_key = f"recover-truncated-write::{rel_path}"
        if "recover-truncated-write" not in self.disabled_rules and self._can_fire(trunc_key, max_doses=2):
            trunc_msg = check_truncated_write(rel_path, content)
            if trunc_msg:
                self._consume(trunc_key, "tell", trunc_msg)
                notes.append(trunc_msg)

        # 2. Stack obligations opened by editing stack source files (any edit re-opens verification obligation)
        suffix = Path(rel_path).suffix.lower()
        norm_rel = rel_path.replace("\\", "/")

        if "typescript" in self.stacks and suffix in (".ts", ".tsx", ".mts", ".cts"):
            if "ts-typecheck-before-finish" not in self.disabled_rules:
                self.open_stack_obligations["ts-typecheck-before-finish"] = (
                    "TypeScript files changed since the last passing typecheck. Run `npx tsc --noEmit` "
                    "(or the project's typecheck command) before finishing, unless no tsconfig applies."
                )
                if self._can_fire("tell::ts-typecheck-before-finish", max_doses=1):
                    msg = (
                        "[MODULATOR · ts-typecheck-before-finish] TypeScript source changed. "
                        "Remember test runners often strip types without checking them — run `npx tsc --noEmit` before finishing."
                    )
                    self._consume("tell::ts-typecheck-before-finish", "tell", msg)
                    notes.append(msg)

        if "rust" in self.stacks and (suffix == ".rs" or Path(rel_path).name == "Cargo.toml"):
            if "rust-cargo-before-finish" not in self.disabled_rules:
                self.open_stack_obligations["rust-cargo-before-finish"] = (
                    "Rust source changed since the last passing `cargo check` / `cargo test`. "
                    "Run `cargo test` or `cargo check` before finishing."
                )

        if "go" in self.stacks and (suffix == ".go" or Path(rel_path).name == "go.mod"):
            if "go-test-before-finish" not in self.disabled_rules:
                self.open_stack_obligations["go-test-before-finish"] = (
                    "Go source changed since the last passing `go test` / `go vet`. "
                    "Run `go test ./...` (or the edited package's tests) before finishing."
                )

        if "django" in self.stacks and "/migrations/" in f"/{norm_rel}" and suffix == ".py":
            if self._can_fire("django-migration-leaves", max_doses=1):
                msg = (
                    "[MODULATOR · django-migrations] A Django migration file was modified. "
                    "Verify there are no conflicting migration leaves (`makemigrations --check --dry-run`) unless skipped by task."
                )
                self._consume("django-migration-leaves", "tell", msg)
                notes.append(msg)

        return notes

    def on_cmd_result(self, command: str, exit_code: int, output: str) -> list[str]:
        """Run `tool_result` detectors after `run_cmd`."""
        if not self.enabled:
            return []
        notes: list[str] = []
        cmd_s = (command or "").strip()
        out_s = output or ""

        # 1. Workhorse habit: `use-edit-tools` when mutating source via sed -i / heredoc
        if SHELL_SOURCE_WRITE_RE.search(cmd_s) and self._can_fire("use-edit-tools", max_doses=1):
            msg = (
                "[MODULATOR · use-edit-tools] Prefer `edit_file` or `write_file` over shell `sed -i` / heredocs "
                "when modifying repository source files so syntax and hygiene checks stay accurate."
            )
            self._consume("use-edit-tools", "tell", msg)
            notes.append(msg)

        # 2. Stack diagnostic: `pytest-empty-selection` (`collected 0 items` / `no tests ran`)
        is_pytest = bool(re.search(r"\bpytest\b", cmd_s))
        is_empty_pytest = is_pytest and bool(PYTEST_EMPTY_RE.search(out_s))
        if is_empty_pytest:
            if self._can_fire("pytest-empty-selection", max_doses=1):
                msg = (
                    "[MODULATOR · pytest-empty-selection] Pytest ran 0 selected tests (`collected 0 items`). "
                    "Check the test file path or `-k` selector — an empty selection does NOT count as a passing verification."
                )
                self._consume("pytest-empty-selection", "tell", msg)
                notes.append(msg)
            return notes

        # 3. Clear stack obligations when matching compiler/test command passes (`exit_code == 0`)
        norm_key = normalize_test_command(cmd_s)
        if exit_code == 0 and norm_key:
            if norm_key.startswith("tsc") or "typecheck" in norm_key:
                self.open_stack_obligations.pop("ts-typecheck-before-finish", None)
            if norm_key.startswith(("cargo check", "cargo test", "cargo clippy")):
                self.open_stack_obligations.pop("rust-cargo-before-finish", None)
            if norm_key.startswith(("go test", "go vet")):
                self.open_stack_obligations.pop("go-test-before-finish", None)

        # 4. Universal `green-checkpoint` regression memory
        if norm_key and "green-checkpoint" not in self.disabled_rules:
            rec = self.checkpoints.get(norm_key)
            if rec is None:
                rec = CheckRecord(raw_cmd=cmd_s)
                self.checkpoints[norm_key] = rec
            if exit_code == 0:
                rec.ever_passed = True
                rec.last_passed = True
                rec.fail_streak = 0
            else:
                rec.last_passed = False
                rec.fail_streak += 1
                warn_key = f"warn::green-checkpoint::{norm_key}"
                if rec.ever_passed and rec.fail_streak >= 2 and self._can_fire(warn_key, max_doses=1):
                    msg = (
                        f"[MODULATOR · green-checkpoint] `{norm_key}` passed earlier in this session "
                        "but has now failed twice in a row. Check recent edits for an unintended regression."
                    )
                    self._consume(warn_key, "tell", msg)
                    notes.append(msg)

        return notes

    def check_finish_gates(self, modified_files: set[str]) -> list[str]:
        """Run `finish` completion gates (`green-checkpoint`, `diff-hygiene`, stack gates) with `max_doses=1`."""
        if not self.enabled:
            return []
        refusals: list[str] = []

        # 1. `green-checkpoint`: hold finish once per regressed check that passed earlier
        if "green-checkpoint" not in self.disabled_rules:
            for norm_key, rec in self.checkpoints.items():
                gate_key = f"finish::green-checkpoint::{norm_key}"
                if rec.ever_passed and not rec.last_passed and self._can_fire(gate_key, max_doses=1):
                    msg = (
                        f"[MODULATOR · green-checkpoint] Finish held: `{rec.raw_cmd}` passed earlier in this "
                        "session but failed on its latest run. Repair the regression and re-run it before finishing "
                        "(unless your task explicitly replaces that behavior)."
                    )
                    self._consume(gate_key, "refuse", msg)
                    refusals.append(msg)

        # 2. Open stack obligations (`ts-typecheck-before-finish`, `rust-cargo-before-finish`, `go-test-before-finish`)
        for rule_id, obligation in list(self.open_stack_obligations.items()):
            gate_key = f"finish::{rule_id}"
            if self._can_fire(gate_key, max_doses=1):
                msg = f"[MODULATOR · {rule_id}] Finish held: {obligation}"
                self._consume(gate_key, "refuse", msg)
                refusals.append(msg)

        # 3. `diff-hygiene`: merge conflict markers, `.only` test locks, leftover `.orig`/`.rej`/`.bak`
        if modified_files and self._can_fire("finish::diff-hygiene", max_doses=1):
            problems = self._scan_diff_hygiene(modified_files)
            if problems:
                msg = (
                    "[MODULATOR · diff-hygiene] Finish held due to uncommitted diff hygiene issues:\n"
                    + "\n".join(f"- {p}" for p in problems)
                    + "\nClean these up before finishing."
                )
                self._consume("finish::diff-hygiene", "refuse", msg)
                refusals.append(msg)

        return refusals

    def _scan_diff_hygiene(self, modified_files: set[str]) -> list[str]:
        problems: list[str] = []
        # Check untracked/modified `.orig`, `.rej`, `.bak` artifacts alongside touched files
        for rel in sorted(modified_files):
            p = self.workdir / rel
            if p.suffix.lower() in (".orig", ".rej", ".bak") and p.exists():
                problems.append(f"Leftover backup/patch artifact `{rel}`")
            for ext in (".orig", ".rej", ".bak"):
                sibling = p.with_name(p.name + ext)
                if sibling.exists():
                    problems.append(f"Untracked patch artifact `{sibling.relative_to(self.workdir)}`")

        if (self.workdir / ".git").exists():
            try:
                proc = subprocess.run(
                    ["git", "diff", "--", *sorted(modified_files)],
                    cwd=str(self.workdir),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    errors="replace",
                )
                cur_file = ""
                for line in (proc.stdout or "").splitlines():
                    if line.startswith("+++ b/"):
                        cur_file = line[6:].strip()
                        continue
                    if line.startswith("+++"):
                        continue
                    if CONFLICT_MARKER_RE.search(line):
                        msg = f"Merge conflict marker in `{cur_file or 'diff'}`"
                        if msg not in problems:
                            problems.append(msg)
                    if FOCUSED_TEST_RE.search(line):
                        msg = f"Focused test lock (`.only` / `fdescribe` / `fit`) added in `{cur_file or 'diff'}`"
                        if msg not in problems:
                            problems.append(msg)
            except Exception:  # noqa: BLE001
                pass
        else:
            for rel in sorted(modified_files):
                p = self.workdir / rel
                if not p.is_file() or p.stat().st_size > MAX_TRUNCATION_CHECK_BYTES:
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                if "<<<<<<< " in txt or ">>>>>>> " in txt:
                    problems.append(f"Merge conflict marker in `{rel}`")
                if re.search(r"\b(?:it|describe|test)\.only\s*\(", txt):
                    problems.append(f"Focused test lock (`.only`) in `{rel}`")
        return problems[:6]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "detected_stacks": list(self.stacks),
            "doses_fired": dict(self.doses_used),
            "green_checkpoints": {
                k: {"ever_passed": v.ever_passed, "last_passed": v.last_passed}
                for k, v in self.checkpoints.items()
            },
            "events": list(self.events_log),
        }
