"""Run Seeduplex inference sequentially on numbered benchmark sample directories."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent


def run_case(sample: Path, args: argparse.Namespace) -> bool:
    """Run or validate one sample and record successful inference completion."""
    audio = sample / f"{args.prefix}input.wav"
    output = sample / f"{args.prefix}output.wav"
    metadata = sample / "metadata.json"
    log_root = sample / "logs" / (args.prefix.rstrip("_") or "default") / "seeduplex"
    completion = log_root / "completed.json"
    if args.validate_only:
        from main import validate_input

        validate_input(audio, metadata if args.mode == "interruption" else None, args.mode)
        return True
    if output.exists() and output.stat().st_size > 44 and not args.overwrite:
        if completion.exists():
            print(f"[skip] {sample.name}: {output.name}", flush=True)
            return True
        raise FileExistsError(f"Unverified output already exists: {output}; use --overwrite")

    completion.unlink(missing_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    attempt_dir = log_root / stamp
    attempt_dir.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        str(SCRIPT_DIR / "main.py"),
        "--audio", str(audio),
        "--mode", args.mode,
        "--metadata", str(metadata),
        "--output-dir", str(attempt_dir),
    ]
    with (attempt_dir / "cli.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    success = code == 0 and output.exists() and output.stat().st_size > 44
    if success:
        completion.write_text(json.dumps({"attempt": stamp}) + "\n", encoding="utf-8")
    else:
        print(f"[error] {sample.name}: inference failed; see {attempt_dir / 'cli.log'}", flush=True)
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--prefix", default="dynamic_", help="Exact prefix: clean_ reads clean_input.wav")
    parser.add_argument("--mode", choices=("single-turn", "interruption"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if any(c in args.prefix for c in ("/", "\\")):
        parser.error("prefix must be a filename prefix")
    args.mode = args.mode or ("single-turn" if args.prefix == "clean_" else "interruption")
    load_dotenv(SCRIPT_DIR.parents[1] / ".env", override=False)
    root = args.root_dir.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset directory does not exist: {root}")
    samples = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not samples:
        parser.error(f"No numbered sample directories in {root}")
    missing = [str(s / f"{args.prefix}input.wav") for s in samples if not (s / f"{args.prefix}input.wav").is_file()]
    if missing:
        parser.error("Missing inputs: " + ", ".join(missing))
    failures = 0
    for sample in samples:
        try:
            success = run_case(sample, args)
        except Exception as exc:
            success = False
            # Keep exception strings out of terminal logs to avoid exposing credentials.
            print(f"[error] {sample.name}: {type(exc).__name__}", flush=True)
        failures += not success
        print(f"[seeduplex] {sample.name}: {'ok' if success else 'failed'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
