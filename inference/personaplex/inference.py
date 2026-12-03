"""Run the installed PersonaPlex offline engine on numbered benchmark samples."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TEXT_PROMPT = (
    "You are a wise and friendly teacher. "
    "Answer questions or provide advice in a clear and engaging way."
)


def run_case(sample: Path, args: argparse.Namespace) -> bool:
    """Run one sample and record successful completion."""
    audio = sample / f"{args.prefix}input.wav"
    output = sample / f"{args.prefix}output.wav"
    if args.validate_only:
        with wave.open(str(audio), "rb") as wav:
            if not wav.getnframes():
                raise ValueError(f"Empty input WAV: {audio}")
        return True

    log_root = sample / "logs" / (args.prefix.rstrip("_") or "default") / "personaplex"
    completion = log_root / "completed.json"
    if output.exists() and output.stat().st_size > 44 and not args.overwrite:
        if completion.is_file():
            print(f"[skip] {sample.name}: {output.name}", flush=True)
            return True
        raise FileExistsError(f"Unverified output already exists: {output}; use --overwrite")

    completion.unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    logs = log_root / stamp
    logs.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, "-m", "moshi.offline",
        "--input-wav", str(audio),
        "--output-wav", str(output),
        "--output-text", str(logs / "generated_text.json"),
        "--text-prompt", args.text_prompt,
        "--voice-prompt", args.voice_prompt,
    ]
    environment = dict(os.environ)
    if args.model_dir is not None:
        command.extend([
            "--voice-prompt-dir", str(args.model_dir / "voices"),
            "--tokenizer", str(args.model_dir / "tokenizer_spm_32k_3.model"),
            "--moshi-weight", str(args.model_dir / "model.safetensors"),
            "--mimi-weight", str(args.model_dir / "tokenizer-e351c8d8-checkpoint125.safetensors"),
        ])
        environment["HF_HUB_OFFLINE"] = "1"
    with (logs / "cli.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
    success = code == 0 and output.is_file() and output.stat().st_size > 44
    if success:
        completion.write_text(json.dumps({"attempt": stamp, "output": str(output)}) + "\n", encoding="utf-8")
    else:
        print(f"[error] {sample.name}: inference failed; see {logs / 'cli.log'}", flush=True)
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument(
        "--model-dir", type=Path,
        help="Local model assets; omit to use the official engine's Hugging Face download/cache",
    )
    parser.add_argument("--prefix", default="dynamic_")
    parser.add_argument("--voice-prompt", default="NATF2.pt")
    parser.add_argument("--text-prompt", default=DEFAULT_TEXT_PROMPT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if any(c in args.prefix for c in ("/", "\\")):
        parser.error("prefix must be a filename prefix")
    if not args.voice_prompt or Path(args.voice_prompt).name != args.voice_prompt or args.voice_prompt in (".", ".."):
        parser.error("voice-prompt must be a filename inside the voices directory")
    if args.model_dir is not None:
        args.model_dir = args.model_dir.expanduser().resolve()
        required = (
            "model.safetensors",
            "tokenizer_spm_32k_3.model",
            "tokenizer-e351c8d8-checkpoint125.safetensors",
            f"voices/{args.voice_prompt}",
        )
        missing_assets = [str(args.model_dir / name) for name in required if not (args.model_dir / name).is_file()]
        if missing_assets:
            parser.error("Missing model assets: " + ", ".join(missing_assets))
    root = args.root_dir.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset directory does not exist: {root}")
    samples = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not samples:
        parser.error("No numbered sample directories")
    missing_inputs = [str(s / f"{args.prefix}input.wav") for s in samples if not (s / f"{args.prefix}input.wav").is_file()]
    if missing_inputs:
        parser.error("Missing inputs: " + ", ".join(missing_inputs))
    failures = 0
    for sample in samples:
        try:
            success = run_case(sample, args)
        except Exception as exc:
            success = False
            print(f"[error] {sample.name}: {type(exc).__name__}", flush=True)
        failures += not success
        print(f"[personaplex] {sample.name}: {'ok' if success else 'failed'}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
