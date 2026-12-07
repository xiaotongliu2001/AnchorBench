#!/usr/bin/env python3
"""Run MiniCPM-o 4.5 full-duplex inference on AnchorBench."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _configure_cache_env() -> None:
    """Apply optional ANCHORBENCH_CACHE_DIR before importing heavy ML libraries."""
    cache_root = os.environ.get("ANCHORBENCH_CACHE_DIR", "").strip()
    if not cache_root:
        return
    root = Path(cache_root).expanduser().resolve()
    mapping = {
        "HF_HOME": root / "hf",
        "TORCH_HOME": root / "torch",
        "XDG_CACHE_HOME": root / "xdg",
        "TMPDIR": root / "tmp",
    }
    for key, path in mapping.items():
        if not os.environ.get(key):
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)


_configure_cache_env()

from engine import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_SEED,
    DEFAULT_SYSTEM_PROMPT,
    POST_ROLL_DEFAULTS_SEC,
    load_input_16k_f32,
    load_native_duplex,
    parse_interruption_bounds_ms,
    resolve_model_identity,
    resolve_ref_audio_path,
    run_single_case,
    sha256_file,
)

TASK_ALIASES = {
    "counting": "counting",
    "count": "counting",
    "walkthrough": "walkthrough",
    "step": "walkthrough",
}


def infer_task_from_dir(root_dir: Path) -> str | None:
    name = root_dir.name.lower()
    has_count = "count" in name
    has_walk = "walkthrough" in name or "step" in name
    if has_count and not has_walk:
        return "counting"
    if has_walk and not has_count:
        return "walkthrough"
    return None


def list_sample_dirs(root_dir: Path, case_ids: set[str] | None = None) -> list[Path]:
    dirs = [p for p in root_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    dirs.sort(key=lambda p: int(p.name))
    if case_ids is not None:
        dirs = [p for p in dirs if p.name in case_ids]
    return dirs


def is_verified_reusable(
    output_wav: Path,
    trace_path: Path,
    *,
    model_identity: str,
    seed: int,
    max_post_roll_sec: float,
    input_sha256: str,
    metadata_sha256: str | None,
    system_prompt: str,
    ref_audio_sha256: str,
    pass_sys_ref_audio: bool,
) -> tuple[bool, str]:
    """Check whether an existing output matches the inputs and inference settings."""
    if not output_wav.exists() and not trace_path.exists():
        return False, "missing"
    if not output_wav.is_file() or output_wav.stat().st_size <= 44:
        return False, "incomplete WAV"
    if not trace_path.is_file():
        return False, "missing completion trace"
    try:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "corrupted trace JSON"
    if trace.get("completed") is not True:
        return False, "incomplete run marker"
    if trace.get("model_identity") != model_identity:
        return False, "model_path changed"
    if trace.get("seed") != seed:
        return False, "seed changed"
    if trace.get("max_post_roll_sec") != max_post_roll_sec:
        return False, "max_post_roll_sec changed"
    if trace.get("input_sha256") != input_sha256:
        return False, "input WAV changed since output was generated"
    if trace.get("metadata_sha256") != metadata_sha256:
        return False, "metadata.json changed since output was generated"
    if trace.get("system_prompt") != system_prompt:
        return False, "system_prompt changed"
    if trace.get("pass_sys_ref_audio") != pass_sys_ref_audio:
        return False, "pass_sys_ref_audio changed"
    if trace.get("ref_audio_sha256") != ref_audio_sha256:
        return False, "reference audio changed"
    return True, "verified"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MiniCPM-o 4.5 full-duplex inference on AnchorBench."
    )
    parser.add_argument(
        "root_dir",
        type=Path,
        help="Dataset working directory containing numbered sample folders (e.g. Evaluation/minicpm/anchor_counting)",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Filename prefix: 'clean_' or 'dynamic_' (inferred from --mode when omitted; defaults to 'dynamic_')",
    )
    parser.add_argument(
        "--mode",
        choices=("single-turn", "interruption"),
        default=None,
        help="Inference mode: 'single-turn' or 'interruption'",
    )
    parser.add_argument(
        "--task",
        choices=tuple(TASK_ALIASES.keys()),
        default=None,
        help="Task name ('counting' or 'walkthrough'); inferred from root_dir name when unambiguous",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help=f"Local directory or HuggingFace repo ID (env: MINICPM_MODEL_PATH, default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--ref-audio",
        default=None,
        help="Reference WAV path for system prompt + Token2wav (env: MINICPM_REF_AUDIO; defaults to model's hermione WAV)",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="System prompt text (env: MINICPM_SYSTEM_PROMPT; defaults to official OpenBMB Audio-Duplex English preset)",
    )
    parser.add_argument(
        "--pass-sys-ref-audio",
        dest="pass_sys_ref_audio",
        action="store_true",
        default=True,
        help="Pass 16kHz reference audio into Thinker system prompt in addition to Token2wav (default)",
    )
    parser.add_argument(
        "--no-sys-ref-audio",
        dest="pass_sys_ref_audio",
        action="store_false",
        help="Pass reference audio only to Token2wav (omit from Thinker system prompt)",
    )
    parser.add_argument(
        "--max-post-roll-sec",
        type=float,
        default=None,
        help="Override post-input trailing silence cap in seconds (must be finite and >= 0)",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=0,
        help="Zero-based shard index for multi-GPU parallel execution (default: 0)",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for multi-GPU parallel execution (default: 1)",
    )
    parser.add_argument(
        "--case-ids",
        default=None,
        help="Optional comma-separated sample IDs to run (e.g. '1,2,3')",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs even if verified outputs already exist",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate sample directories, WAV readability, and metadata without loading the model",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for PyTorch and NumPy (default: {DEFAULT_SEED})",
    )
    return parser


def resolve_prefix_and_mode(
    parser: argparse.ArgumentParser, raw_prefix: str | None, raw_mode: str | None
) -> tuple[str, str]:
    mode = raw_mode
    prefix = raw_prefix

    if prefix is not None and any(sep in prefix for sep in ("/", "\\")):
        parser.error("--prefix must be a filename prefix without path separators")

    if prefix is None and mode is None:
        return "dynamic_", "interruption"
    if prefix is None:
        assert mode is not None
        return ("clean_" if mode == "single-turn" else "dynamic_"), mode
    if mode is None:
        return prefix, ("single-turn" if prefix == "clean_" else "interruption")

    if prefix == "clean_" and mode != "single-turn":
        parser.error("Conflicting flags: --prefix clean_ requires --mode single-turn")
    if prefix == "dynamic_" and mode != "interruption":
        parser.error("Conflicting flags: --prefix dynamic_ requires --mode interruption")
    return prefix, mode


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    prefix, mode = resolve_prefix_and_mode(parser, args.prefix, args.mode)

    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        parser.error(f"--shard-id must be in [0, {args.num_shards - 1}]")

    root_dir = args.root_dir.expanduser().resolve()
    if not root_dir.is_dir():
        parser.error(f"Dataset directory does not exist: {root_dir}")

    task = TASK_ALIASES[args.task] if args.task else infer_task_from_dir(root_dir)
    if args.max_post_roll_sec is not None:
        if not (math.isfinite(args.max_post_roll_sec) and args.max_post_roll_sec >= 0.0):
            parser.error("--max-post-roll-sec must be finite and >= 0")
        max_post_roll_sec = float(args.max_post_roll_sec)
    else:
        if task is None:
            parser.error(
                f"Cannot infer task from directory name {root_dir.name!r}; "
                "pass --task counting|walkthrough or --max-post-roll-sec explicitly"
            )
        max_post_roll_sec = POST_ROLL_DEFAULTS_SEC[(task, mode)]

    case_filter = (
        {item.strip() for item in args.case_ids.split(",") if item.strip()}
        if args.case_ids
        else None
    )
    all_cases = list_sample_dirs(root_dir, case_filter)
    if not all_cases:
        parser.error(f"No numbered sample directories found in {root_dir}")

    input_name = f"{prefix}input.wav"
    output_name = f"{prefix}output.wav"
    missing_inputs = [str(d / input_name) for d in all_cases if not (d / input_name).is_file()]
    if missing_inputs:
        preview = ", ".join(missing_inputs[:5])
        more = f" (+{len(missing_inputs) - 5} more)" if len(missing_inputs) > 5 else ""
        parser.error(f"Missing input audio files: {preview}{more}")

    shard_cases = [
        case_dir for idx, case_dir in enumerate(all_cases) if idx % args.num_shards == args.shard_id
    ]

    if args.validate_only:
        for case_dir in shard_cases:
            load_input_16k_f32(case_dir / input_name)
            if mode == "interruption":
                parse_interruption_bounds_ms(case_dir / "metadata.json", strict=True)
        print(
            f"[minicpm] validated {len(shard_cases)}/{len(all_cases)} cases "
            f"(prefix={prefix!r}, mode={mode}, task={task or 'custom'})",
            flush=True,
        )
        return 0

    model_path = args.model_path or os.environ.get("MINICPM_MODEL_PATH") or DEFAULT_MODEL
    ref_audio_arg = args.ref_audio or os.environ.get("MINICPM_REF_AUDIO")
    system_prompt = (
        args.system_prompt
        if args.system_prompt is not None
        else os.environ.get("MINICPM_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)
    )
    ref_audio_path = resolve_ref_audio_path(model_path, ref_audio_arg)
    ref_audio_sha256 = sha256_file(Path(ref_audio_path))
    model_identity = resolve_model_identity(model_path)

    # Identify samples that require inference before loading the model.
    pending_cases: list[tuple[Path, str, str | None]] = []
    skipped = 0
    for case_dir in shard_cases:
        in_wav = case_dir / input_name
        out_wav = case_dir / output_name
        trace_path = out_wav.with_name(out_wav.stem + "_trace.json")
        in_hash = sha256_file(in_wav)
        meta_path = case_dir / "metadata.json"
        meta_hash = (
            sha256_file(meta_path)
            if (mode == "interruption" and meta_path.is_file())
            else None
        )
        if not args.overwrite:
            reusable, reason = is_verified_reusable(
                out_wav,
                trace_path,
                model_identity=model_identity,
                seed=args.seed,
                max_post_roll_sec=max_post_roll_sec,
                input_sha256=in_hash,
                metadata_sha256=meta_hash,
                system_prompt=system_prompt,
                ref_audio_sha256=ref_audio_sha256,
                pass_sys_ref_audio=args.pass_sys_ref_audio,
            )
            if reusable:
                print(f"[skip] {case_dir.name}: {output_name}", flush=True)
                skipped += 1
                continue
            if reason != "missing":
                raise FileExistsError(
                    f"Existing output for case {case_dir.name} cannot be reused ({reason}): "
                    f"{out_wav}. Pass --overwrite to regenerate."
                )
        pending_cases.append((case_dir, in_hash, meta_hash))

    print(
        f"[minicpm] mode={mode} prefix={prefix} task={task or 'custom'} "
        f"shard={args.shard_id}/{args.num_shards} pending={len(pending_cases)} "
        f"skipped={skipped} sys_ref_audio={args.pass_sys_ref_audio}",
        flush=True,
    )
    if not pending_cases:
        return 0

    import numpy as np
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[shard {args.shard_id}] Loading and warming up MiniCPM-o 4.5...", flush=True)
    duplex, ref_audio_16k = load_native_duplex(
        model_path,
        ref_audio_path,
        pass_sys_ref_audio=args.pass_sys_ref_audio,
        system_prompt=system_prompt,
    )
    print(f"[shard {args.shard_id}] Warmup complete.", flush=True)

    done = 0
    failed = 0
    for idx, (case_dir, in_hash, meta_hash) in enumerate(pending_cases, 1):
        in_wav = case_dir / input_name
        out_wav = case_dir / output_name
        try:
            summary = run_single_case(
                duplex,
                in_wav,
                out_wav,
                model_identity=model_identity,
                seed=args.seed,
                system_prompt=system_prompt,
                ref_audio_16k=ref_audio_16k,
                ref_audio_path=ref_audio_path,
                ref_audio_sha256=ref_audio_sha256,
                pass_sys_ref_audio=args.pass_sys_ref_audio,
                mode=mode,
                max_post_roll_sec=max_post_roll_sec,
                input_sha256=in_hash,
                metadata_sha256=meta_hash,
            )
            done += 1
            snippet = summary["full_text"].replace("\n", " ")[:80]
            print(
                f"[shard {args.shard_id}] ({idx}/{len(pending_cases)}) case={case_dir.name} "
                f"out_dur={summary['aligned_audio_duration_ms']/1000:.2f}s "
                f"first_rx={summary['first_received_chunk_ms']}ms text={snippet!r}",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            print(
                f"[shard {args.shard_id}] ERROR case={case_dir.name}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"[minicpm] shard={args.shard_id} finished: done={done}, skipped={skipped}, failed={failed}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
