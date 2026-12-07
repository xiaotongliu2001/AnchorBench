"""Run Freeze-Omni inference on numbered benchmark sample directories."""

from __future__ import annotations

import argparse
import importlib
import json
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--server-url", required=True, help="Freeze-Omni server host:port")
    parser.add_argument("--prefix", default="dynamic_")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-extra-seconds", type=float, default=600.0)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.max_extra_seconds <= 0:
        parser.error("max-extra-seconds must be positive")
    if any(c in args.prefix for c in ("/", "\\")):
        parser.error("prefix must be a filename prefix")
    root = args.root_dir.expanduser().resolve()
    samples = sorted((s for s in root.iterdir() if s.is_dir() and s.name.isdigit()), key=lambda s: int(s.name))
    if not samples:
        parser.error("No numbered sample directories")
    for sample in samples:
        if not (sample / f"{args.prefix}input.wav").is_file():
            parser.error(f"Missing input: {sample}")
    if args.validate_only:
        print(json.dumps({"inputs": len(samples), "model": "freeze-omni"}))
        return 0
    engine = importlib.import_module("engine")
    failures = 0
    for sample in samples:
        audio = sample / f"{args.prefix}input.wav"
        output = sample / f"{args.prefix}output.wav"
        completion = sample / "logs" / (args.prefix.rstrip("_") or "default") / "freeze-omni" / "completed.json"
        if output.exists() and output.stat().st_size > 44 and completion.exists() and not args.overwrite:
            print(f"[skip] {sample.name}: {output.name}")
            continue
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        logs = sample / "logs" / (args.prefix.rstrip("_") or "default") / "freeze-omni" / stamp
        logs.mkdir(parents=True, exist_ok=False)
        completion.unlink(missing_ok=True)
        try:
            with (logs / "cli.log").open("w") as handle, redirect_stdout(handle), redirect_stderr(handle):
                for attempt in range(20):
                    client = engine.FreezeOmniClient(args.server_url, audio, output, 3.0, args.max_extra_seconds)
                    client.log_path = logs / "server_log.txt"
                    if client.run(10.0):
                        break
                    if attempt == 19:
                        raise RuntimeError(f"Incomplete Freeze-Omni session: {client.failure_reason}")
                    time.sleep(3.0)
                (logs / "summary.json").write_text(json.dumps({"termination_reason": client.termination_reason,
                    "tail_limit_seconds": args.max_extra_seconds, "timing": client.timing}) + "\n")
                if client.termination_reason == "tail_limit":
                    raise RuntimeError("Freeze-Omni tail limit reached")
            if not output.exists() or output.stat().st_size <= 44:
                raise RuntimeError("No output audio")
            completion.write_text(json.dumps({"attempt": stamp, "output": str(output)}) + "\n")
            print(f"[ok] {sample.name}", flush=True)
        except Exception as exc:
            (logs / "error.json").write_text(json.dumps({"error_type": type(exc).__name__,
                "message": str(exc), "traceback": traceback.format_exc()}) + "\n")
            failures += 1
            print(f"[failed] {sample.name}: {type(exc).__name__}", flush=True)
            if args.fail_fast:
                return 1
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
