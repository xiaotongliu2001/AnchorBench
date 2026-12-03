"""Run GPT inference on numbered benchmark sample directories."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent


def run_case(sample: Path, args: argparse.Namespace) -> bool:
    audio = sample / f"{args.prefix}input.wav"
    output = sample / f"{args.prefix}output.wav"
    log_root = sample / "logs" / (args.prefix.rstrip("_") or "default") / "gpt"
    if output.exists() and output.stat().st_size > 44 and not args.overwrite and not args.validate_only:
        # Only successful adapter runs have a completion record. Legacy outputs
        # without it must be explicitly overwritten rather than silently accepted.
        if (log_root / "completed.json").exists():
            print(f"[skip] {sample.name}: {output.name}", flush=True)
            return True
        raise FileExistsError(f"Unverified output already exists: {output}; use --overwrite")
    metadata = sample / "metadata.json"
    if args.validate_only:
        import wave

        with wave.open(str(audio), "rb") as wav:
            if wav.getsampwidth() not in (2, 4) or not wav.getnframes():
                raise ValueError(f"Unsupported or empty GPT WAV: {audio}")
        return True
    (log_root / "completed.json").unlink(missing_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    attempt_dir = log_root / stamp
    attempt_dir.mkdir(parents=True, exist_ok=False)
    command = [
        "node",
        str(BASE / "cli.js"),
        "--input",
        str(audio),
        "--output",
        str(output),
        "--model",
        args.model,
        "--metadata",
        str(metadata),
        "--events",
        str(attempt_dir / "events.jsonl"),
    ]
    with (attempt_dir / "cli.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    success = code == 0 and output.exists() and output.stat().st_size > 44
    if success:
        (log_root / "completed.json").write_text(json.dumps({"attempt": stamp}) + "\n")
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description="Run gpt on numbered benchmark sample folders")
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--prefix", default="dynamic_", help="Exact prefix: clean_ reads clean_input.wav")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=("single-turn", "interruption"))
    parser.add_argument(
        "--model",
        default="gpt-realtime-2.1",
        help="GPT model",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or any(c in args.prefix for c in ("/", "\\")):
        parser.error("workers must be positive and prefix must be a filename prefix")
    args.mode = args.mode or ("single-turn" if args.prefix == "clean_" else "interruption")
    load_dotenv(BASE.parents[1] / ".env", override=False)
    root = args.root_dir.expanduser().resolve()
    samples = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not samples:
        parser.error("No numbered sample directories")
    missing = [str(s / f"{args.prefix}input.wav") for s in samples if not (s / f"{args.prefix}input.wav").is_file()]
    if missing:
        parser.error("Missing inputs: " + ", ".join(missing))
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_case, sample, args): sample for sample in samples}
        for future in as_completed(pending):
            try:
                success = future.result()
            except Exception as exc:
                success = False
                # Avoid leaking credentials from network exception strings.
                print(f"[error] {pending[future].name}: {type(exc).__name__}", flush=True)
            failures += not success
            print(f"[gpt] {pending[future].name}: {'ok' if success else 'failed'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
