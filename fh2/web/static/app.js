/* fh2 Web Studio Client — Pure Vanilla JS (SSE live streaming, accessible tabs, native dialogs) */

(() => {
  "use strict";

  const THEME_KEY = "fh2-color-scheme";
  const PROMPT_TEMPLATES = {
    bugfix:
      "Reproduce the failing test(s) in this repository, inspect the root cause in the target module, apply a minimal surgical fix without modifying existing tests, and verify with pytest.",
    feature:
      "Implement the requested CLI/module enhancement cleanly following the repository's existing patterns, add unit tests covering normal and edge cases, and run pytest to verify.",
    audit:
      "Audit the target module for boundary and error-handling bugs, write a focused reproduction check, patch any verified defect cleanly, and confirm all tests pass.",
  };

  let activeRunId = null;
  let activeEventSource = null;
  let harnessFilesCache = {};
  let presetsCache = {};

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  async function apiGet(path) {
    const res = await fetch(path, { headers: { Accept: "application/json" } });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function apiPost(path, payload) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  /* ── Theme Management (follows Modern Web Guidance dark-mode-toggle) ── */
  const darkMql = window.matchMedia("(prefers-color-scheme: dark)");

  function getStoredScheme() {
    try {
      const v = localStorage.getItem(THEME_KEY);
      return v === "light" || v === "dark" ? v : null;
    } catch {
      return null;
    }
  }

  function applyColorScheme(stored) {
    const meta = $('meta[name="color-scheme"]');
    if (meta) {
      meta.content = stored || "light dark";
    }
    const sel = $("#cfg-theme-select");
    if (sel) {
      const sysNow = darkMql.matches ? "dark" : "light";
      const sysOpt = sel.querySelector('option[value="system"]');
      if (sysOpt) {
        sysOpt.textContent = `System Default (Currently ${sysNow})`;
      }
      sel.value = stored || "system";
    }
  }

  function setExplicitScheme(choice) {
    if (choice === "system") {
      try {
        localStorage.removeItem(THEME_KEY);
      } catch {}
      applyColorScheme(null);
      return;
    }
    try {
      localStorage.setItem(THEME_KEY, choice);
    } catch {}
    applyColorScheme(choice);
  }

  function toggleTwoStateComfort() {
    const stored = getStoredScheme();
    const sysScheme = darkMql.matches ? "dark" : "light";
    const currentRendered = stored || sysScheme;
    const target = currentRendered === "dark" ? "light" : "dark";
    if (target === sysScheme) {
      try {
        localStorage.removeItem(THEME_KEY);
      } catch {}
      applyColorScheme(null);
    } else {
      try {
        localStorage.setItem(THEME_KEY, target);
      } catch {}
      applyColorScheme(target);
    }
  }

  darkMql.addEventListener("change", () => applyColorScheme(getStoredScheme()));
  window.addEventListener("storage", (ev) => {
    if (ev.key === THEME_KEY) {
      applyColorScheme(getStoredScheme());
    }
  });

  /* ── Accessible Tabs (roving tabindex + selection follows focus + until-found sync) ── */
  function initTabs() {
    const tabs = $$('[role="tab"]');
    const panels = $$('[role="tabpanel"]');

    function selectTab(targetTab, moveFocus = false) {
      for (const tab of tabs) {
        const isSelected = tab === targetTab;
        tab.setAttribute("aria-selected", String(isSelected));
        tab.tabIndex = isSelected ? 0 : -1;
      }
      for (const panel of panels) {
        const isMatch = panel.getAttribute("aria-labelledby") === targetTab.id;
        if (isMatch) {
          panel.removeAttribute("hidden");
        } else {
          panel.setAttribute("hidden", "until-found");
        }
      }
      targetTab.scrollIntoView({ block: "nearest", inline: "nearest" });
      if (moveFocus) {
        targetTab.focus();
      }
      if (targetTab.id === "tab-harness") {
        loadHarnessTab();
      } else if (targetTab.id === "tab-benchmarks") {
        loadSessionsList();
      }
    }

    for (const tab of tabs) {
      tab.addEventListener("click", () => selectTab(tab, false));
      tab.addEventListener("keydown", (e) => {
        const idx = tabs.indexOf(tab);
        let nextIdx = -1;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx !== -1) {
          e.preventDefault();
          selectTab(tabs[nextIdx], true);
        }
      });
    }

    for (const panel of panels) {
      panel.addEventListener("beforematch", () => {
        const tab = document.getElementById(panel.getAttribute("aria-labelledby"));
        if (tab) selectTab(tab, false);
      });
    }
  }

  /* ── Native Modal <dialog> Helpers + Safari closedby="any" Light-Dismiss Fallback ── */
  function initDialogs() {
    const dialogs = $$("dialog");
    for (const dlg of dialogs) {
      dlg.addEventListener("close", () => {
        dlg.returnValue = "";
      });
    }
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dialog) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dialog of $$('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (e) => {
          pressedOutside = outside(e, dialog);
        });
        dialog.addEventListener("pointerup", (e) => {
          if (pressedOutside && outside(e, dialog)) dialog.close();
        });
      }
    }

    $("#btn-open-launch-guide").addEventListener("click", () => {
      $("#launch-guide-dialog").showModal();
    });
  }

  /* ── Diff Rendering ── */
  function renderColoredDiff(diffText, statusText, statText) {
    const viewer = $("#diff-viewer");
    const badge = $("#diff-stat-badge");
    badge.textContent = statText || (diffText ? "Modified working tree" : "Clean working tree");

    if (!diffText && !statusText) {
      viewer.textContent = "No uncommitted diff in current workspace.";
      return;
    }
    const header = statusText ? `# git status --short\n${statusText}\n\n` : "";
    const full = header + (diffText || "");
    viewer.textContent = "";
    const frag = document.createDocumentFragment();
    for (const line of full.split("\n")) {
      const span = document.createElement("span");
      if (line.startsWith("+") && !line.startsWith("+++")) span.className = "diff-add";
      else if (line.startsWith("-") && !line.startsWith("---")) span.className = "diff-del";
      else if (line.startsWith("@@")) span.className = "diff-hunk";
      span.textContent = line + "\n";
      frag.appendChild(span);
    }
    viewer.appendChild(frag);
  }

  async function refreshWorkspaceDiff(workdirOverride = "") {
    const wd = (workdirOverride || $("#run-workdir").value || "").trim();
    if (!wd) return;
    try {
      const res = await apiGet(`/api/diff?workdir=${encodeURIComponent(wd)}`);
      renderColoredDiff(res.diff, res.status, res.stat);
    } catch (err) {
      $("#diff-viewer").textContent = `Could not inspect diff: ${err.message}`;
    }
  }

  /* ── Meter & Event Stream ── */
  function updateMeterUI(meter, statusLabel) {
    if (statusLabel) {
      $("#meter-status").textContent = statusLabel;
    }
    if (!meter || typeof meter !== "object") return;
    const saved =
      meter.frontier_tokens_saved_pct !== undefined
        ? `${Number(meter.frontier_tokens_saved_pct).toFixed(1)}%`
        : "100.0%";
    $("#meter-saved").textContent = saved;
    $("#meter-frontier").textContent = Number(meter.frontier_total_tokens || 0).toLocaleString();
    $("#meter-qwen").textContent = Number(meter.qwen_total_tokens || 0).toLocaleString();
    $("#meter-watchdog").textContent = `${meter.drift_wakeups || 0} wakes (${Number(meter.lfm3_total_tokens || 0).toLocaleString()}t)`;
    $("#meter-chunks").textContent = `${meter.chunks_dispatched || 0} chunks · ${meter.elapsed_s || 0}s`;
  }

  function describeEvent(ev) {
    const t = ev.type || "event";
    if (t === "session_start") {
      return {
        tag: "FREEHAND",
        cls: "ev-tag-freehand",
        title: `Session ${ev.session_id || ""} started (${ev.provider || ""})`,
        body: `Workspace: ${ev.workdir}\nVerify: ${ev.verify_cmd || "(none)"}`,
      };
    }
    if (t === "frontier_action") {
      const p = ev.payload || {};
      const detail = p.cmd || p.title || p.summary || p.feature || JSON.stringify(p);
      return {
        tag: `FREEHAND · T${ev.turn}`,
        cls: "ev-tag-freehand",
        title: `Action: ${ev.action}`,
        body: String(detail),
      };
    }
    if (t === "bash_result") {
      return {
        tag: `BASH · exit=${ev.exit_code}`,
        cls: ev.exit_code === 0 ? "ev-tag-freehand" : "ev-tag-error",
        title: `$ ${ev.cmd}`,
        body: ev.output || "(no output)",
      };
    }
    if (t === "worker_start") {
      return {
        tag: "QWEN4 · START",
        cls: "ev-tag-worker",
        title: `${ev.chunk_id}: ${ev.title}`,
        body: `Max turns: ${ev.max_turns} | Target files: ${(ev.target_files || []).join(", ") || "(auto)"}`,
      };
    }
    if (t === "worker_tool") {
      return {
        tag: `QWEN4 · T${ev.turn}`,
        cls: ev.ok ? "ev-tag-worker" : "ev-tag-error",
        title: `${ev.tool}(${ev.args_preview || ""})`,
        body: ev.obs_preview || "",
      };
    }
    if (t === "watchdog_check") {
      return {
        tag: "LFM3 WATCHDOG",
        cls: ev.choice === "wake_freehand_drift" ? "ev-tag-watchdog" : "ev-tag-worker",
        title: `Turn ${ev.worker_turn}: ${ev.choice} (conf=${ev.confidence})`,
        body: ev.rationale || "",
      };
    }
    if (t === "drift_wakeup" || t === "drift_decision") {
      return {
        tag: "DRIFT WAKEUP",
        cls: "ev-tag-watchdog",
        title: t === "drift_wakeup" ? `Waking FreeHand on ${ev.chunk_id}` : `FreeHand steer decision`,
        body: JSON.stringify(ev.alert || ev.decision || {}, null, 2),
      };
    }
    if (t === "worker_verify") {
      return {
        tag: ev.verified ? "VERIFY · PASS" : "VERIFY · FAIL",
        cls: ev.verified ? "ev-tag-worker" : "ev-tag-error",
        title: ev.verify_cmd,
        body: ev.output_preview || `exit_code=${ev.exit_code}`,
      };
    }
    if (t === "worker_done") {
      return {
        tag: ev.ok ? "QWEN4 · DONE" : "QWEN4 · INCOMPLETE",
        cls: ev.ok ? "ev-tag-worker" : "ev-tag-error",
        title: `${ev.turns} turns · ${ev.tool_calls} tool calls · ${ev.wall_s}s`,
        body: `Modified: ${(ev.modified_files || []).join(", ") || "(none)"}\n${ev.summary || ""}`,
      };
    }
    if (t === "vote_cast") {
      const o = ev.outcome || {};
      return {
        tag: "QUORUM VOTE",
        cls: "ev-tag-freehand",
        title: `${o.bucket_key} (${o.vote_count}/${o.quorum_required})`,
        body: o.message || "",
      };
    }
    if (t === "modulator_init" || t === "modulator_notice" || t === "modulator_finish_held") {
      return {
        tag: t === "modulator_finish_held" ? "MODULATOR · GATE" : "MODULATOR",
        cls: t === "modulator_finish_held" ? "ev-tag-watchdog" : "ev-tag-worker",
        title: t === "modulator_init" ? `Detected stacks: ${(ev.stacks || []).join(", ")}` : "Runtime rule triggered",
        body: (ev.refusals || ev.notes || []).join("\n"),
      };
    }
    if (t === "witness_start" || t === "witness_probe" || t === "witness_done" || t === "witness_replay") {
      const wr = ev.result || {};
      return {
        tag: "WITNESS CHECK",
        cls: wr.reproduced_failure ? "ev-tag-error" : "ev-tag-watchdog",
        title:
          t === "witness_start"
            ? "Probing patch in disposable workspace copy"
            : t === "witness_done"
              ? `Verdict: ${wr.verdict} (reproduced=${Boolean(wr.reproduced_failure)})`
              : `${ev.tool || "replay"} ${ev.repro_cmd || ""}`,
        body: wr.rationale || ev.args_preview || "",
      };
    }
    if (t === "session_done") {
      const r = ev.result || {};
      return {
        tag: r.ok ? "COMPLETE" : "FINISHED",
        cls: r.ok ? "ev-tag-worker" : "ev-tag-error",
        title: r.ok ? "Task succeeded" : "Task ended with errors",
        body: r.summary || "",
      };
    }
    if (t === "run_error" || t === "cancel_requested" || t === "worker_cancelled" || t === "session_cancelled") {
      return {
        tag: "STATUS",
        cls: "ev-tag-error",
        title: t,
        body: ev.error || "Run interrupted by user.",
      };
    }
    return {
      tag: t.toUpperCase(),
      cls: "ev-tag-freehand",
      title: ev.chunk_id || ev.session_id || "",
      body: ev.preview || JSON.stringify(ev),
    };
  }

  function appendEventRow(ev) {
    if (ev.type === "worker_turn" && !ev.preview) {
      return; // worker_tool renders richer detail on tool-call turns
    }
    const stream = $("#event-stream");
    const placeholder = stream.querySelector(".stream-placeholder");
    if (placeholder) placeholder.remove();

    const info = describeEvent(ev);
    const row = document.createElement("div");
    row.className = "ev-row";

    const head = document.createElement("div");
    head.className = "ev-head";
    const tag = document.createElement("span");
    tag.className = `ev-tag ${info.cls}`;
    tag.textContent = info.tag;
    const title = document.createElement("strong");
    title.textContent = info.title;
    head.append(tag, title);
    row.appendChild(head);

    if (info.body) {
      const pre = document.createElement("pre");
      pre.className = "ev-body";
      pre.textContent = info.body;
      row.appendChild(pre);
    }

    stream.appendChild(row);
    stream.scrollTop = stream.scrollHeight;
  }

  function attachRunStream(run) {
    if (activeEventSource) {
      activeEventSource.close();
      activeEventSource = null;
    }
    activeRunId = run.run_id;
    $("#stream-run-badge").textContent = `${run.run_id} · ${run.status}`;
    $("#btn-cancel-run").disabled = run.status !== "running";
    $("#btn-start-run").disabled = run.status === "running";
    $("#event-stream").textContent = "";
    updateMeterUI(run.meter, `Running (${run.provider})`);

    const es = new EventSource(`/api/runs/${encodeURIComponent(run.run_id)}/events`);
    activeEventSource = es;

    es.onmessage = (msg) => {
      try {
        const ev = JSON.parse(msg.data);
        appendEventRow(ev);
        if (ev.meter) updateMeterUI(ev.meter, "Running");
        if (ev.type === "worker_tool" || ev.type === "worker_done" || ev.type === "session_done") {
          refreshWorkspaceDiff(run.workdir);
        }
      } catch {}
    };

    es.addEventListener("end", (msg) => {
      es.close();
      if (activeEventSource === es) activeEventSource = null;
      try {
        const summary = JSON.parse(msg.data);
        $("#stream-run-badge").textContent = `${summary.run_id} · ${summary.status}`;
        updateMeterUI(summary.meter, `Finished (${summary.status})`);
      } catch {}
      $("#btn-cancel-run").disabled = true;
      $("#btn-start-run").disabled = false;
      refreshWorkspaceDiff(run.workdir);
      loadRunsList();
    });

    es.onerror = () => {
      es.close();
      if (activeEventSource === es) activeEventSource = null;
      $("#btn-cancel-run").disabled = true;
      $("#btn-start-run").disabled = false;
      loadRunsList();
    };
  }

  async function loadRunsList() {
    try {
      const data = await apiGet("/api/runs");
      const list = $("#recent-runs-list");
      list.textContent = "";
      if (!data.runs || data.runs.length === 0) {
        const li = document.createElement("li");
        li.className = "empty-note";
        li.textContent = "No runs started in this session yet.";
        list.appendChild(li);
        return;
      }
      for (const r of data.runs) {
        const li = document.createElement("li");
        li.className = "run-item";
        const left = document.createElement("span");
        left.textContent = `${r.run_id}: ${r.task.slice(0, 48)}`;
        const badge = document.createElement("span");
        badge.className =
          r.status === "succeeded"
            ? "badge badge-ok"
            : r.status === "failed"
              ? "badge badge-err"
              : "badge badge-neutral";
        badge.textContent = r.status;
        li.append(left, badge);
        li.addEventListener("click", () => {
          $("#run-workdir").value = r.workdir;
          attachRunStream(r);
        });
        list.appendChild(li);
      }
    } catch {}
  }

  /* ── Harness² & Quorum Tab ── */
  async function loadHarnessTab() {
    try {
      const data = await apiGet("/api/harness");
      $("#h2-version-badge").textContent = data.version;
      $("#h2-dir-label").textContent = data.active_harness_dir;
      $("#pill-harness").textContent = `Harness² ${data.version}`;
      const alwaysOnChars = (data.census && data.census.always_on_chars) || 0;
      $("#h2-budget-used").textContent = Number(alwaysOnChars).toLocaleString();

      harnessFilesCache = data.files || {};
      const sel = $("#h2-file-select");
      const prev = sel.value;
      sel.textContent = "";
      const names = Object.keys(harnessFilesCache).sort();
      for (const name of names) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        sel.appendChild(opt);
      }
      const chosen = names.includes(prev) ? prev : names[0] || "";
      sel.value = chosen;
      $("#h2-file-viewer").textContent = harnessFilesCache[chosen] || "";

      const tbody = $("#quorum-buckets-tbody");
      tbody.textContent = "";
      const buckets = data.buckets || [];
      if (buckets.length === 0) {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.textContent = "No quorum votes cast yet";
        tr.append(th);
        for (let i = 0; i < 4; i++) {
          const td = document.createElement("td");
          td.textContent = "—";
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      } else {
        for (const b of buckets) {
          const tr = document.createElement("tr");
          const th = document.createElement("th");
          th.scope = "row";
          th.textContent = b.bucket_key;
          const tdComp = document.createElement("td");
          tdComp.textContent = b.component;
          const tdVotes = document.createElement("td");
          tdVotes.textContent = `${b.vote_count} / ${data.quorum_required}`;
          const tdStatus = document.createElement("td");
          const sBadge = document.createElement("span");
          sBadge.className = b.status === "merged" ? "badge badge-ok" : "badge badge-neutral";
          sBadge.textContent = b.status;
          tdStatus.appendChild(sBadge);
          const tdVer = document.createElement("td");
          tdVer.textContent = b.merged_version != null ? `v${b.merged_version}` : "pending";
          tr.append(th, tdComp, tdVotes, tdStatus, tdVer);
          tbody.appendChild(tr);
        }
      }
    } catch (err) {
      $("#h2-file-viewer").textContent = `Failed to load Harness² tree: ${err.message}`;
    }
  }

  /* ── Sessions & Benchmarks Tab ── */
  function populateBenchmarks(bm) {
    if (!bm) return;
    const rows = bm.version_progression || [];
    const tbody = $("#progression-tbody");
    tbody.textContent = "";
    for (const r of rows) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = r.version;
      const tdSuite = document.createElement("td");
      tdSuite.textContent = r.suite;
      const tdArch = document.createElement("td");
      tdArch.textContent = r.architecture;
      const tdScore = document.createElement("td");
      tdScore.textContent = r.score;
      const tdSaved = document.createElement("td");
      tdSaved.textContent = r.frontier_saved;
      tr.append(th, tdSuite, tdArch, tdScore, tdSaved);
      tbody.appendChild(tr);
    }
  }

  async function loadSessionsList() {
    try {
      const data = await apiGet("/api/sessions");
      const tbody = $("#sessions-tbody");
      tbody.textContent = "";
      const sessions = data.sessions || [];
      if (sessions.length === 0) {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.textContent = "No saved FreeHand sessions yet";
        tr.appendChild(th);
        for (let i = 0; i < 5; i++) {
          const td = document.createElement("td");
          td.textContent = "—";
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
        return;
      }
      for (const s of sessions) {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.textContent = s.session_id;
        const tdOk = document.createElement("td");
        tdOk.textContent = s.ok === true ? "PASS" : s.ok === false ? "FAIL" : "in-progress";
        const tdChunks = document.createElement("td");
        tdChunks.textContent = String(s.chunks_count || 0);
        const tdSaved = document.createElement("td");
        const pct = s.meter && s.meter.frontier_tokens_saved_pct;
        tdSaved.textContent = pct !== undefined ? `${pct}%` : "—";
        const tdSum = document.createElement("td");
        tdSum.textContent = (s.summary || s.task || "").slice(0, 90);
        const tdBtn = document.createElement("td");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-secondary btn-xs";
        btn.textContent = "Transcript";
        btn.addEventListener("click", () => openSessionModal(s.session_id));
        tdBtn.appendChild(btn);
        tr.append(th, tdOk, tdChunks, tdSaved, tdSum, tdBtn);
        tbody.appendChild(tr);
      }
    } catch {}
  }

  async function openSessionModal(sessionId) {
    const dlg = $("#session-dialog");
    $("#session-dialog-title").textContent = `Session ${sessionId}`;
    $("#session-dialog-meta").textContent = "Loading transcript.json...";
    $("#session-dialog-content").textContent = "";
    dlg.showModal();
    try {
      const data = await apiGet(`/api/sessions/${encodeURIComponent(sessionId)}`);
      const s = data.session || {};
      const m = (s.result && s.result.meter) || {};
      $("#session-dialog-meta").textContent =
        `Frontier: ${m.frontier_total_tokens || 0}t · Qwen4: ${m.qwen_total_tokens || 0}t · Saved: ${m.frontier_tokens_saved_pct ?? 100}%`;
      $("#session-dialog-content").textContent = JSON.stringify(
        { result: s.result, transcript: s.transcript },
        null,
        2
      );
    } catch (err) {
      $("#session-dialog-content").textContent = `Error: ${err.message}`;
    }
  }

  /* ── Populate Config & Status ── */
  function hydrateConfigForm(cfg) {
    presetsCache = cfg.presets || {};
    if (!$("#run-workdir").value) {
      $("#run-workdir").value = cfg.default_workdir || ".";
    }
    $("#run-provider").value = cfg.frontier_provider || "auto";
    $("#run-max-turns").value = cfg.max_orchestrator_turns || 12;

    $("#cfg-qwen-base").value = cfg.qwen_api_base || "http://127.0.0.1:18080/v1";
    $("#cfg-qwen-model").value = cfg.qwen_model || "qwen4-35b-a3b";
    $("#cfg-qwen-effort").value = cfg.qwen_reasoning_effort || "low";
    $("#cfg-qwen-key").value = "";
    $("#cfg-qwen-key-hint").textContent = cfg.has_qwen_api_key
      ? `Saved key: ${cfg.qwen_api_key_masked}`
      : "No bearer key required for local llama-server / Ollama";

    $("#cfg-frontier-provider").value = cfg.frontier_provider || "auto";
    $("#cfg-frontier-base").value = cfg.frontier_api_base || "";
    $("#cfg-frontier-model").value = cfg.frontier_model || "";
    $("#cfg-frontier-env").value = cfg.frontier_api_key_env || "";
    $("#cfg-frontier-key").value = "";
    $("#cfg-frontier-key-hint").textContent = cfg.has_frontier_api_key
      ? `Active key (${cfg.frontier_api_key_source}): ${cfg.frontier_api_key_masked}`
      : `Key status: ${cfg.frontier_api_key_source} (Solo Qwen4 works without any key)`;

    $("#cfg-s1-url").value = cfg.system1_url || "";
    $("#cfg-s1-model").value = cfg.system1_model || "lfm3-1.7b";
    $("#cfg-default-workdir").value = cfg.default_workdir || ".";

    $("#pill-qwen").textContent = `Qwen4: ${cfg.qwen_model}`;
    $("#pill-frontier").textContent = `Frontier: ${cfg.resolved_frontier_provider}`;
  }

  async function probeEndpoint(target) {
    const payload = {
      target,
      qwen_api_base: $("#cfg-qwen-base").value.trim(),
      qwen_model: $("#cfg-qwen-model").value.trim(),
      qwen_api_key: $("#cfg-qwen-key").value.trim() || undefined,
      frontier_provider: $("#cfg-frontier-provider").value,
      frontier_api_base: $("#cfg-frontier-base").value.trim(),
      frontier_model: $("#cfg-frontier-model").value.trim(),
      frontier_api_key: $("#cfg-frontier-key").value.trim() || undefined,
      system1_url: $("#cfg-s1-url").value.trim(),
    };
    const show = (id, obj) => {
      const el = $(id);
      if (!el || !obj) return;
      if (obj.ok) {
        const ms = obj.models_latency_ms || obj.latency_ms;
        const note = obj.note || (obj.available_models || []).slice(0, 3).join(", ") || "Connected";
        el.textContent = `ONLINE${ms ? ` (${ms} ms)` : ""} — ${note}`;
        el.style.color = "var(--ok)";
      } else {
        const fb = obj.fallback ? ` [Fallback: ${obj.fallback}]` : "";
        el.textContent = `OFFLINE — ${obj.error || "unreachable"}${fb}`;
        el.style.color = obj.fallback ? "var(--warn)" : "var(--err)";
      }
    };
    try {
      const res = await apiPost("/api/probe", payload);
      if (res.qwen) show("#probe-qwen-result", res.qwen);
      if (res.frontier) show("#probe-frontier-result", res.frontier);
      if (res.system1) show("#probe-system1-result", res.system1);
    } catch (err) {
      $("#cfg-save-feedback").textContent = `Probe failed: ${err.message}`;
    }
  }

  /* ── Wire Up Event Listeners ── */
  function bindEvents() {
    $("#btn-quick-theme").addEventListener("click", toggleTwoStateComfort);
    $("#cfg-theme-select").addEventListener("change", (e) => setExplicitScheme(e.target.value));

    for (const chip of $$(".chip[data-template]")) {
      chip.addEventListener("click", () => {
        const key = chip.dataset.template;
        if (PROMPT_TEMPLATES[key]) {
          $("#run-task").value = PROMPT_TEMPLATES[key];
          $("#run-task").focus();
        }
      });
    }

    $("#btn-refresh-diff").addEventListener("click", () => refreshWorkspaceDiff());
    $("#btn-reload-runs").addEventListener("click", loadRunsList);
    $("#btn-clear-stream").addEventListener("click", () => {
      $("#event-stream").textContent = "";
    });

    $("#run-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fb = $("#run-form-feedback");
      fb.textContent = "";
      try {
        const res = await apiPost("/api/runs", {
          workdir: $("#run-workdir").value.trim(),
          provider: $("#run-provider").value,
          engine: $("#run-engine").value,
          task: $("#run-task").value.trim(),
          verify_cmd: $("#run-verify").value.trim(),
          difficulty: $("#run-difficulty").value,
          max_turns: Number($("#run-max-turns").value || 12),
          enable_witness: Boolean($("#run-witness") && $("#run-witness").checked),
        });
        attachRunStream(res.run);
        loadRunsList();
      } catch (err) {
        fb.textContent = err.message;
        fb.style.color = "var(--err)";
      }
    });

    $("#btn-cancel-run").addEventListener("click", async () => {
      if (!activeRunId) return;
      try {
        await apiPost(`/api/runs/${encodeURIComponent(activeRunId)}/cancel`, {});
      } catch {}
    });

    $("#cfg-frontier-provider").addEventListener("change", (e) => {
      const p = presetsCache[e.target.value];
      if (p) {
        if (p.api_base) $("#cfg-frontier-base").value = p.api_base;
        if (p.model) $("#cfg-frontier-model").value = p.model;
        if (p.api_key_env !== undefined) $("#cfg-frontier-env").value = p.api_key_env;
      }
    });

    for (const btn of $$("[data-probe]")) {
      btn.addEventListener("click", () => probeEndpoint(btn.dataset.probe));
    }
    $("#btn-probe-all").addEventListener("click", () => probeEndpoint("all"));

    $("#config-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fb = $("#cfg-save-feedback");
      fb.textContent = "Saving...";
      try {
        const res = await apiPost("/api/config", {
          qwen_api_base: $("#cfg-qwen-base").value.trim(),
          qwen_model: $("#cfg-qwen-model").value.trim(),
          qwen_reasoning_effort: $("#cfg-qwen-effort").value,
          qwen_api_key: $("#cfg-qwen-key").value.trim() || undefined,
          frontier_provider: $("#cfg-frontier-provider").value,
          frontier_api_base: $("#cfg-frontier-base").value.trim(),
          frontier_model: $("#cfg-frontier-model").value.trim(),
          frontier_api_key_env: $("#cfg-frontier-env").value.trim(),
          frontier_api_key: $("#cfg-frontier-key").value.trim() || undefined,
          system1_url: $("#cfg-s1-url").value.trim(),
          system1_model: $("#cfg-s1-model").value.trim(),
          default_workdir: $("#cfg-default-workdir").value.trim(),
        });
        hydrateConfigForm(res.config);
        fb.textContent = "Saved configuration to .fh2/ui_config.json.";
        fb.style.color = "var(--ok)";
      } catch (err) {
        fb.textContent = `Save failed: ${err.message}`;
        fb.style.color = "var(--err)";
      }
    });

    $("#h2-file-select").addEventListener("change", (e) => {
      $("#h2-file-viewer").textContent = harnessFilesCache[e.target.value] || "";
    });

    $("#vote-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fb = $("#vote-feedback");
      fb.textContent = "Submitting vote...";
      try {
        const res = await apiPost("/api/vote", {
          component: $("#vote-component").value,
          feature: $("#vote-feature").value.trim(),
          proposal: $("#vote-proposal").value.trim(),
          offline_probe: true,
        });
        const o = res.outcome || {};
        fb.textContent = o.message || `Vote recorded (${o.vote_count}/${o.quorum_required}).`;
        fb.style.color = o.merged ? "var(--ok)" : "var(--fg-primary)";
        await loadHarnessTab();
      } catch (err) {
        fb.textContent = `Vote failed: ${err.message}`;
        fb.style.color = "var(--err)";
      }
    });

    $("#btn-refresh-sessions").addEventListener("click", loadSessionsList);
  }

  async function bootstrap() {
    applyColorScheme(getStoredScheme());
    initTabs();
    initDialogs();
    bindEvents();

    try {
      const status = await apiGet("/api/status");
      $("#app-version").textContent = `v${status.version}`;
      const h2v = status.doctor && status.doctor.harness2 && status.doctor.harness2.active_version;
      if (h2v) $("#pill-harness").textContent = `Harness² ${h2v}`;
      if (status.config) hydrateConfigForm(status.config);
      if (status.benchmarks) populateBenchmarks(status.benchmarks);
      await loadRunsList();
      await refreshWorkspaceDiff();
    } catch (err) {
      $("#run-form-feedback").textContent = `Backend connection error: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
