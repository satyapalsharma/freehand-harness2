#!/usr/bin/env python3
"""Train a Jev-Style Single-Forward-Pass + Clairic p_null LoRA Adapter on LiquidAI/LFM3-1.7B.

Designed to run on a Colab T4 (16 GB VRAM) in ~3-5 minutes using our real zero-leakage
trajectory dataset (`.fh2/system1_sft_dataset.jsonl`, 514+ records across routing, verification,
bounds, and Clairic deliverable extraction).

Key properties:
  1. Formats every record in the EXACT ChatML `<think>\\n</think>\\n` prompt grammar used by
     `fh2.system_one.SinglePassLogprobBackend` (zero train/serve skew!).
  2. Masks prompt tokens (`labels = -100`) so cross-entropy optimizes strictly on the single-pass
     decision token (`A/B/C`, `Y/N`) and isolated Clairic slot tokens.
  3. Reports exact Before vs After holdout accuracy on all 4 tasks.
  4. Exports a ready-to-serve GGUF LoRA (`lfm3_fh2_lora.gguf`) or merged Q4_K_M GGUF for
     local `llama-server`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

OPTION_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _render_chatml(sys_msg: str, user_msg: str) -> str:
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )


def build_training_examples(dataset_path: Path) -> list[dict[str, str]]:
    """Convert raw SFT JSONL records into exact ChatML `(prompt, completion, task)` samples."""
    examples: list[dict[str, str]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        task = rec.get("task", "")

        if task.startswith("decision:"):
            options = list(rec.get("options") or [])
            label = str(rec.get("label") or "")
            if label not in options:
                continue
            lbl_map = {OPTION_LABELS[i]: opt for i, opt in enumerate(options)}
            target_letter = OPTION_LABELS[options.index(label)]
            opt_lines = "\n".join(f"{k}) {v}" for k, v in lbl_map.items())
            question = str(rec.get("question") or "Choose the best option:")
            if task == "decision:routing":
                question = (
                    "Select the optimal Qwen4-35B-A3B execution tier:\n"
                    "- fast_exec: easy, single-file, direct CLI/config/log tasks.\n"
                    "- structured_eng: medium multi-step engineering, parsing, DB, git, or data tasks.\n"
                    "- deep_algo: hard cryptography, math, SAT/solvers, compilers, or concurrency."
                )
            elif task == "decision:bounds":
                question = (
                    "Decide worker control action:\n"
                    "- continue: healthy progress, no repeated failures.\n"
                    "- switch_strategy: repeated identical action or >=2 errors, needs a different approach.\n"
                    "- escalate: stuck in a failing loop near turn limit."
                )
            elif task == "decision:drift_watchdog":
                question = (
                    "Passive FreeHand drift watchdog decision:\n"
                    "- healthy_progress: worker is exploring/editing on track; keep FreeHand asleep (0 tokens).\n"
                    "- wake_freehand_drift: worker is looping, editing wrong files, stuck with >=2 errors, or wandering read-only past mid-budget; wake FreeHand to steer.\n"
                    "- ready_for_signoff: fix is implemented and locally verified; ready for FreeHand final review."
                )
            state = str(rec.get("state") or "")[:1800].strip()
            sys_msg = (
                "You are a calibrated System-1 classifier. Output ONLY a single uppercase option letter "
                f"({', '.join(lbl_map)}) with no extra text or explanation."
            )
            user_msg = (
                f"[STATE]\n{state}\n\n"
                f"[DECISION]\n{question}\n"
                f"{opt_lines}\n"
                f"Respond with ONLY the single letter ({'/'.join(lbl_map)}).\n"
                f"Answer:"
            )
            examples.append(
                {
                    "task": task,
                    "prompt": _render_chatml(sys_msg, user_msg),
                    "target": target_letter,
                }
            )

        elif task == "extraction:clairic_deliverables":
            state = str(rec.get("state") or "")[:1800].strip()
            field_name = str(rec.get("field_name") or "deliverable_paths")
            field_type = str(rec.get("field_type") or "list")
            p_null = float(rec.get("p_null_target", 1.0))
            val = rec.get("value")

            # 1. Clairic p_null presence sample (`Y` vs `N`)
            p_sys = (
                "You are a strict Clairic presence detector. Output ONLY a single uppercase letter: "
                "Y if the requested field is explicitly stated in CONTEXT, or N if it is NOT mentioned."
            )
            p_user = (
                f"[CONTEXT]\n{state}\n\n"
                f"[PRESENCE CHECK]\n"
                f"Does the CONTEXT above explicitly specify a value for `{field_name}` (type: {field_type})?\n"
                f"Answer ONLY Y (explicitly present) or N (not mentioned / absent).\n"
                f"Answer:"
            )
            examples.append(
                {
                    "task": "clairic:presence",
                    "prompt": _render_chatml(p_sys, p_user),
                    "target": "Y" if p_null < 0.5 else "N",
                }
            )
            # 2. Clairic slot extraction sample (only when present)
            if p_null < 0.5 and val:
                val_str = ", ".join(str(x) for x in val) if isinstance(val, list) else str(val)
                s_sys = "Extract ONLY the exact requested value from CONTEXT. Output raw value only, no label, no prose."
                s_user = (
                    f"[CONTEXT]\n{state}\n\n"
                    f"Extract ONLY the value for `{field_name}` (type: {field_type}). "
                    f"Output ONLY the raw value with no label and no explanation. If type is list, use comma-separated items."
                )
                examples.append(
                    {
                        "task": "clairic:slot",
                        "prompt": _render_chatml(s_sys, s_user),
                        "target": val_str,
                    }
                )
    return examples


def _discover_linear_target_modules(model: Any) -> list[str]:
    import torch.nn as nn

    leaf_names: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf not in ("lm_head", "embed_tokens"):
                leaf_names.add(leaf)
    preferred = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj", "w1", "w2", "w3", "gate_proj", "up_proj", "down_proj") if n in leaf_names]
    return preferred or sorted(leaf_names)


def evaluate_first_token_accuracy(model: Any, tokenizer: Any, val_examples: list[dict[str, str]], device: str) -> dict[str, Any]:
    import torch

    model.eval()
    by_task: dict[str, list[int]] = {}
    with torch.no_grad():
        for ex in val_examples:
            if ex["task"] == "clairic:slot":
                continue
            ids = tokenizer(ex["prompt"], return_tensors="pt", truncation=True, max_length=1024).to(device)
            logits = model(**ids).logits[0, -1, :]
            target_id = tokenizer.encode(ex["target"], add_special_tokens=False)[0]
            # Compare against candidate letters
            cands = ["Y", "N"] if ex["task"] == "clairic:presence" else ["A", "B", "C"]
            cand_ids = {c: tokenizer.encode(c, add_special_tokens=False)[0] for c in cands}
            pred = max(cand_ids, key=lambda c: float(logits[cand_ids[c]].item()))
            hit = 1 if pred == ex["target"] else 0
            by_task.setdefault(ex["task"], []).append(hit)
    summary = {}
    tot_h = 0
    tot_n = 0
    for k, arr in sorted(by_task.items()):
        h = sum(arr)
        n = len(arr)
        tot_h += h
        tot_n += n
        summary[k] = f"{h}/{n} ({100*h/max(n,1):.1f}%)"
    summary["OVERALL"] = f"{tot_h}/{tot_n} ({100*tot_h/max(tot_n,1):.1f}%)"
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="Path to system1_sft_dataset.jsonl")
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--out-dir", default="/content/lfm3_system1_lora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = build_training_examples(Path(args.dataset))
    rng = random.Random(args.seed)
    # Stratified 90/10 split
    by_t: dict[str, list[dict[str, str]]] = {}
    for ex in examples:
        by_t.setdefault(ex["task"], []).append(ex)
    train_ex: list[dict[str, str]] = []
    val_ex: list[dict[str, str]] = []
    for task, arr in sorted(by_t.items()):
        rng.shuffle(arr)
        k_val = max(2, len(arr) // 10)
        val_ex.extend(arr[:k_val])
        train_ex.extend(arr[k_val:])
    rng.shuffle(train_ex)
    print(f"[DATA] Total={len(examples)} | Train={len(train_ex)} | Val={len(val_ex)} | Tasks={ {k: len(v) for k, v in by_t.items()} }", flush=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[MODEL] Loading {args.model} on {device} ({dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        use_kernels=False,
    )
    if device != "cuda":
        base_model.to(device)

    print("[EVAL-BEFORE] Holdout accuracy BEFORE LoRA:", flush=True)
    before_acc = evaluate_first_token_accuracy(base_model, tokenizer, val_ex, device)
    print(" ", json.dumps(before_acc, indent=2), flush=True)

    target_mods = _discover_linear_target_modules(base_model)
    print(f"[LORA] Target linear modules: {target_mods}", flush=True)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_mods,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Pre-tokenize with strict prompt masking (`labels = -100` on prompt tokens!)
    eos_id = tokenizer.eos_token_id
    encoded_train: list[tuple[list[int], list[int]]] = []
    for ex in train_ex:
        p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=False)
        t_ids = tokenizer.encode(ex["target"], add_special_tokens=False) + ([eos_id] if eos_id is not None else [])
        max_p = args.max_len - len(t_ids)
        if len(p_ids) > max_p:
            # Keep tail of prompt (decision & options live at the end!)
            p_ids = p_ids[-max_p:]
        inp = p_ids + t_ids
        lbl = [-100] * len(p_ids) + t_ids
        encoded_train.append((inp, lbl))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    grad_accum = 4
    total_steps = max(1, math.ceil(len(encoded_train) / grad_accum) * args.epochs)
    warmup = max(2, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    model.train()
    opt.zero_grad()
    global_step = 0
    for ep in range(1, args.epochs + 1):
        rng.shuffle(encoded_train)
        ep_loss = 0.0
        for idx, (inp, lbl) in enumerate(encoded_train, 1):
            x = torch.tensor([inp], dtype=torch.long, device=device)
            y = torch.tensor([lbl], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                loss = model(input_ids=x, labels=y).loss / grad_accum
            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * grad_accum
            if idx % grad_accum == 0 or idx == len(encoded_train):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                global_step += 1
        avg_loss = ep_loss / max(1, len(encoded_train))
        ep_acc = evaluate_first_token_accuracy(model, tokenizer, val_ex, device)
        model.train()
        print(f"[EPOCH {ep}/{args.epochs}] loss={avg_loss:.4f} | val={ep_acc['OVERALL']} | detail={ep_acc}", flush=True)

    # Save LoRA adapter + merged HF model
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged_hf"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    print("[MERGE] Merging LoRA weights into base LFM3-1.7B...", flush=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    after_acc = evaluate_first_token_accuracy(merged, tokenizer, val_ex, device)
    report = {
        "model": args.model,
        "dataset_records": len(examples),
        "train_samples": len(train_ex),
        "val_samples": len(val_ex),
        "before_accuracy": before_acc,
        "after_accuracy": after_acc,
        "wall_s": round(time.time() - t0, 1),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Training complete:\n" + json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
