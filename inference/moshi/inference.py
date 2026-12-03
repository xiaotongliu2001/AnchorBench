"""Run Moshi inference on numbered benchmark samples."""

from __future__ import annotations

import argparse
import json
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def websocket_url(address: str) -> str:
    """Resolve a server address to its chat endpoint."""
    parts = urlsplit(address if "://" in address else f"ws://{address}")
    schemes = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}
    if parts.scheme not in schemes or not parts.hostname:
        raise ValueError("Expected a host:port or HTTP/WebSocket URL")
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    authority = f"{host}:{parts.port or 8998}"
    path = parts.path.rstrip("/")
    if not path.endswith("/api/chat"):
        path += "/api/chat"
    return urlunsplit((schemes[parts.scheme], authority, path, parts.query, ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--server-url", default="127.0.0.1:8998")
    parser.add_argument("--prefix", default="dynamic_")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if any(c in args.prefix for c in ("/", "\\")):
        parser.error("prefix must be a filename prefix")
    try:
        url = websocket_url(args.server_url)
    except ValueError as exc:
        parser.error(str(exc))
    root = args.root_dir.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset directory does not exist: {root}")
    samples = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not samples:
        parser.error("No numbered sample directories")
    for sample in samples:
        if not (sample / f"{args.prefix}input.wav").is_file():
            parser.error(f"Missing input: {sample / f'{args.prefix}input.wav'}")
    if args.validate_only:
        print(json.dumps({"inputs": len(samples), "server_url": url}))
        return 0

    from engine import MoshiFileClient

    failures = 0
    for sample in samples:
        output = sample / f"{args.prefix}output.wav"
        log_root = sample / "logs" / (args.prefix.rstrip("_") or "default") / "moshi"
        completion = log_root / "completed.json"
        if output.is_file() and output.stat().st_size > 44 and completion.is_file() and not args.overwrite:
            print(f"[skip] {sample.name}", flush=True)
            continue
        if output.exists() and not args.overwrite:
            failures += 1
            print(f"[failed] {sample.name}: existing output; use --overwrite", flush=True)
            continue
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        logs = log_root / stamp
        logs.mkdir(parents=True, exist_ok=False)
        completion.unlink(missing_ok=True)
        try:
            with (logs / "cli.log").open("w", encoding="utf-8") as handle, redirect_stdout(handle), redirect_stderr(handle):
                client = MoshiFileClient(url, sample / f"{args.prefix}input.wav", output)
                client.run()
            if not output.is_file() or output.stat().st_size <= 44:
                raise RuntimeError("No output audio")
            if client.termination_reason == "connection_closed":
                raise RuntimeError("Server closed before audio collection finished")
            summary = {"termination_reason": client.termination_reason, "tail_limit_seconds": 30.0}
            (logs / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
            completion.write_text(json.dumps({"attempt": stamp, "output": str(output)}) + "\n", encoding="utf-8")
            print(f"[ok] {sample.name}", flush=True)
        except Exception as exc:
            failures += 1
            (logs / "error.json").write_text(json.dumps({"error": str(exc)}) + "\n", encoding="utf-8")
            print(f"[failed] {sample.name}: {exc}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
