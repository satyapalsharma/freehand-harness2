#!/usr/bin/env node
/**
 * Zero-dependency Node/npx launcher for FreeHand x Harness² (`fh2`).
 *
 * Because `fh2` uses 100% Python 3.11+ standard library (with Google Research Harness²
 * vendored under `fh2/_vendor/harness2`), `npx freehand-harness2 <cmd>` runs directly
 * from this package's bundled `fh2/` tree without requiring `pip install` or a virtualenv.
 */

import { spawn, spawnSync } from "node:child_process";
import { dirname, resolve, delimiter } from "node:path";
import { fileURLToPath } from "node:url";

const pkgRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function findPython311() {
  const candidates = [];
  if (process.env.FH2_PYTHON) {
    candidates.push([process.env.FH2_PYTHON, []]);
  }
  candidates.push(
    ["python3", []],
    ["python", []],
    ["python3.13", []],
    ["python3.12", []],
    ["python3.11", []],
  );
  if (process.platform === "win32") {
    candidates.push(["py", ["-3"]]);
  }

  for (const [cmd, prefix] of candidates) {
    const check = spawnSync(
      cmd,
      [...prefix, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"],
      { stdio: "ignore" },
    );
    if (check.status === 0) {
      return { cmd, prefix };
    }
  }
  return null;
}

const py = findPython311();
if (!py) {
  process.stderr.write(
    "ERROR: `freehand-harness2` requires Python 3.11 or newer on PATH.\n" +
      "Install Python 3.11+ (e.g. `brew install python`, `uv python install 3.12`, or https://python.org) and retry.\n",
  );
  process.exit(1);
}

const existingPyPath = process.env.PYTHONPATH || "";
const mergedPyPath = existingPyPath ? `${pkgRoot}${delimiter}${existingPyPath}` : pkgRoot;

const child = spawn(
  py.cmd,
  [...py.prefix, "-m", "fh2", ...process.argv.slice(2)],
  {
    stdio: "inherit",
    env: {
      ...process.env,
      PYTHONPATH: mergedPyPath,
    },
  },
);

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    if (!child.killed) {
      child.kill(sig);
    }
  });
}

child.on("exit", (code, signal) => {
  if (signal) {
    process.exit(1);
  }
  process.exit(code ?? 0);
});
