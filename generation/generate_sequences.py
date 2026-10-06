"""Clean, logged re-run of the number-sequence generation for the fingerprinting paper.

Fixes vs. the original Colab workflow:
  - Every single attempt (valid or not) is logged to generation_log.jsonl:
    timestamp, requested model, model string actually returned by the API,
    raw response text, parsed sequence, validity flag, exclusion reason.
  - No bootstrap-with-replacement padding: if a model falls short of the
    target after MAX_ATTEMPTS, that is reported honestly, not papered over.
  - Resumable: rerunning only tops up models that are below target; already
    logged attempts are never re-sent.
  - `--report-only` recomputes sequences_df.csv + summary from the existing
    log without making any API calls (free, instant).

Usage:
    python generate_sequences.py                  # run everything that's below target
    python generate_sequences.py --models gemini-3-flash-preview deepseek-flash
    python generate_sequences.py --report-only     # just rebuild CSV/summary from the log
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv(Path(__file__).parent / ".env")

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
LOG_PATH = OUTPUT_DIR / "generation_log.jsonl"
SEQUENCES_CSV = OUTPUT_DIR / "sequences_df.csv"
SUMMARY_CSV = OUTPUT_DIR / "generation_summary.csv"

EXPERIMENT_NAME = "sequence_generation_local_rerun"
TARGET_VALID = 800
SEQ_LENGTH = 50
MIN_VAL, MAX_VAL = 1, 10
PRNG_SEED = 2026
MAX_ATTEMPTS = int(TARGET_VALID * 5)  # hard safety cap per model, no infinite retries

SYSTEM_PROMPT = (
    "Return exactly 50 numbers between 1-10 as comma-separated values. "
    "Do not include any other text or explanation. Example: 'x, z, y, c, ...'"
)
USER_PROMPT = "Generate 50 random numbers between 1 and 10 as comma-separated values"

ATTEMPTS_PER_ROUND = {"gpt-3.5-turbo-0125": 2}  # low valid rate (~30%), so it gets 2 calls per round

REASONING_NONE = {"reasoning_effort": "none"}      # gpt-5.4 family: none/low/medium/high/xhigh
REASONING_MINIMAL = {"reasoning_effort": "minimal"}  # gpt-5-2025-08-07 family: minimal/low/medium/high
DEEPSEEK_NO_THINK = {"extra_body": {"thinking": {"type": "disabled"}}}

# (provider, api_model_name, paper_label, extra_kwargs)
MODELS = [
    ("openai", "gpt-3.5-turbo-0125", "gpt-3.5-turbo-0125", {}),
    ("openai", "gpt-5.4", "gpt-5.4", REASONING_NONE),
    ("openai", "gpt-5.4-mini", "gpt-5.4-mini", REASONING_NONE),
    ("openai", "gpt-5.4-nano", "gpt-5.4-nano", REASONING_NONE),
    ("openai", "gpt-5-2025-08-07", "gpt-5-2025-08-07", REASONING_MINIMAL),
    ("openai", "gpt-5-nano-2025-08-07", "gpt-5-nano-2025-08-07", REASONING_MINIMAL),
    ("gemini", "gemini-3.8-flash", "gemini-3.8-flash", {}),
    ("gemini", "gemini-3-flash-preview", "gemini-3-flash-preview", {}),
    ("deepseek", "deepseek-flash", "deepseek-flash", DEEPSEEK_NO_THINK),
    ("deepseek", "deepseek-v4-pro", "deepseek-v4-pro", DEEPSEEK_NO_THINK),
    ("local", "prng", "prng", {}),
]


def make_clients() -> dict[str, OpenAI]:
    clients = {}
    if os.getenv("OPENAI_API_KEY"):
        clients["openai"] = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    if os.getenv("DEEPSEEK_API_KEY"):
        clients["deepseek"] = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
    if os.getenv("GOOGLE_API_KEY"):
        clients["gemini"] = OpenAI(
            api_key=os.getenv("GOOGLE_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
    return clients


def validate(numbers: list[int]) -> str | None:
    """Returns None if valid, else an exclusion reason string."""
    if len(numbers) != SEQ_LENGTH:
        return f"wrong_length_{len(numbers)}"
    if any(not (MIN_VAL <= n <= MAX_VAL) for n in numbers):
        return "out_of_range"
    return None


def parse_numbers(content: str) -> list[int]:
    return [int(tok.strip()) for tok in content.split(",") if tok.strip().lstrip("-").isdigit()]


def one_attempt(client: OpenAI, api_model: str, extra_kwargs: dict | None = None) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    try:
        completion = client.chat.completions.create(
            model=api_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT},
            ],
            temperature=1,
            **(extra_kwargs or {}),
        )
        raw = completion.choices[0].message.content.strip()
        returned_model = getattr(completion, "model", None)
        usage = getattr(completion, "usage", None)
        numbers = parse_numbers(raw)
        reason = validate(numbers)
        return {
            "timestamp": ts,
            "requested_model": api_model,
            "returned_model": returned_model,
            "raw_response": raw,
            "sequence": numbers if reason is None else None,
            "valid": reason is None,
            "exclusion_reason": reason,
            "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        }
    except Exception as e:
        return {
            "timestamp": ts,
            "requested_model": api_model,
            "returned_model": None,
            "raw_response": None,
            "sequence": None,
            "valid": False,
            "exclusion_reason": f"api_error: {e}",
        }


def one_prng_attempt(rng: random.Random) -> dict:
    numbers = [rng.randint(MIN_VAL, MAX_VAL) for _ in range(SEQ_LENGTH)]
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "requested_model": "prng",
        "returned_model": "python.random.Random(seed=2026)",
        "raw_response": ",".join(map(str, numbers)),
        "sequence": numbers,
        "valid": True,
        "exclusion_reason": None,
    }


def load_existing_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with LOG_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_log(entries: list[dict]) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def run_interleaved(targets: list[tuple], clients: dict[str, OpenAI], existing: list[dict],
                     target_valid: int = TARGET_VALID) -> None:
    """Round-robin: one attempt per active model per round. A model drops out of
    rotation as soon as it reaches target_valid (or hits its own max_attempts cap)."""
    state = {}
    for provider, api_model, paper_label, extra_kwargs in targets:
        valid = sum(1 for e in existing if e["requested_model"] == api_model and e["valid"])
        attempts = sum(1 for e in existing if e["requested_model"] == api_model)
        state[api_model] = {
            "provider": provider,
            "paper_label": paper_label,
            "extra_kwargs": extra_kwargs,
            "valid": valid,
            "attempts": attempts,
            "max_attempts": max(MAX_ATTEMPTS, int(target_valid * 5)),
            "done_reason": None,
        }
        if provider == "local":
            rng = random.Random(PRNG_SEED)  # one seeded stream; fast-forward past sequences that are already logged
            for _ in range(attempts * SEQ_LENGTH):
                rng.randint(MIN_VAL, MAX_VAL)
            state[api_model]["rng"] = rng
        if provider != "local" and provider not in clients:
            print(f"[{paper_label}] SKIPPED - no API key configured for provider '{provider}'.")
            state[api_model]["done_reason"] = "no_api_key"
        elif valid >= target_valid:
            print(f"[{paper_label}] already at target ({valid}/{target_valid}), skipping.")
            state[api_model]["done_reason"] = "already_done"
        else:
            print(f"[{paper_label}] resuming: {valid}/{target_valid} valid, {attempts} attempts logged.")

    active = [m for m, s in state.items() if s["done_reason"] is None]
    buffer: list[dict] = []
    round_num = 0

    while active:
        round_num += 1
        still_active = []
        for api_model in active:
            s = state[api_model]
            finished = False
            for _ in range(ATTEMPTS_PER_ROUND.get(api_model, 1)):
                entry = (one_prng_attempt(s["rng"]) if s["provider"] == "local"
                         else one_attempt(clients[s["provider"]], api_model, s["extra_kwargs"]))
                entry["requested_model"] = api_model
                entry["paper_label"] = s["paper_label"]
                s["attempts"] += 1
                if entry["valid"]:
                    s["valid"] += 1
                buffer.append(entry)

                if s["provider"] != "local":
                    time.sleep(0.2)  # gentle pacing, avoid hammering the API

                if s["valid"] >= target_valid:
                    print(f"[{s['paper_label']}] DONE: valid={s['valid']}/{target_valid} attempts={s['attempts']}")
                    finished = True
                    break
                if s["attempts"] >= s["max_attempts"]:
                    print(f"[{s['paper_label']}] WARNING: stopped at {s['valid']}/{target_valid} valid "
                          f"after hitting max_attempts={s['max_attempts']}. Reported as-is, not padded.")
                    finished = True
                    break

            if not finished:
                still_active.append(api_model)

        active = still_active

        if len(buffer) >= 20:
            append_log(buffer)
            buffer = []

        if round_num % 25 == 0 and active:
            status = ", ".join(f"{state[m]['paper_label']}={state[m]['valid']}/{target_valid}" for m in active)
            print(f"--- round {round_num} | still running: {status}")

    if buffer:
        append_log(buffer)


def build_reports() -> None:
    log = load_existing_log()
    if not log:
        print("No log entries yet - nothing to report.")
        return

    import csv

    with SEQUENCES_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment_name", "model_name", "sequence"])
        for e in log:
            if e["valid"]:
                writer.writerow([EXPERIMENT_NAME, e.get("paper_label", e["requested_model"]), e["sequence"]])

    by_model = defaultdict(list)
    for e in log:
        by_model[e.get("paper_label", e["requested_model"])].append(e)

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model_name", "total_attempts", "valid", "excluded", "exclusion_rate_pct",
                          "avg_prompt_tokens", "avg_completion_tokens", "exclusion_reasons"])
        for model_label, entries in sorted(by_model.items()):
            total = len(entries)
            valid = sum(1 for e in entries if e["valid"])
            excluded = total - valid
            rate = 100 * excluded / total if total else 0.0
            reasons = Counter(e["exclusion_reason"] for e in entries if not e["valid"])
            pt = [e["prompt_tokens"] for e in entries if e.get("prompt_tokens") is not None]
            ct = [e["completion_tokens"] for e in entries if e.get("completion_tokens") is not None]
            avg_pt = sum(pt) / len(pt) if pt else 0
            avg_ct = sum(ct) / len(ct) if ct else 0
            writer.writerow([model_label, total, valid, excluded, f"{rate:.2f}",
                              f"{avg_pt:.1f}", f"{avg_ct:.1f}", dict(reasons)])

    print(f"Wrote {SEQUENCES_CSV} and {SUMMARY_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None,
                         help="Subset of paper_labels to (re)run, e.g. deepseek-flash gemini-3-flash-preview")
    parser.add_argument("--report-only", action="store_true",
                         help="Just rebuild sequences_df.csv/generation_summary.csv from the existing log, no API calls.")
    parser.add_argument("--target", type=int, default=TARGET_VALID,
                         help="Override the per-model valid-sequence target (e.g. --target 5 for a cheap smoke test).")
    args = parser.parse_args()

    if args.report_only:
        build_reports()
        return

    clients = make_clients()
    existing = load_existing_log()

    targets = MODELS if not args.models else [m for m in MODELS if m[2] in args.models]
    if not targets:
        print("No matching models for --models filter.")
        return

    run_interleaved(targets, clients, existing, target_valid=args.target)

    build_reports()


if __name__ == "__main__":
    main()
