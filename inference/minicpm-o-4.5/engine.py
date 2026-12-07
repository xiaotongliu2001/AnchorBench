"""MiniCPM-o 4.5 full-duplex streaming engine for AnchorBench."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from timeline import (
    ReceivedAudioChunk,
    build_aligned_audio,
    find_voiced_bounds_ms,
    read_pcm16_mono_wav,
    write_pcm16_mono_wav_atomic,
)

# Official MiniCPM-o 4.5 streaming constants
INPUT_SR = 16000
OUTPUT_SR = 24000
FIRST_CHUNK_MS = 1035.0
CHUNK_MS = 1000.0
GAP_TOLERANCE_MS = 30.0
DEFAULT_SEED = 42

DEFAULT_MODEL = "openbmb/MiniCPM-o-4_5"
DEFAULT_REF_RELPATH = "assets/audio_cases/hermione__system_ref_audio.wav"

# Official OpenBMB Audio-Duplex English Call preset system prompt
DEFAULT_SYSTEM_PROMPT = (
    "Replicate the tone and style from the input audio. "
    "Your task is to be a helpful assistant using this voice pattern. "
    "Please answer the user's questions seriously and in a high quality. "
    "Please chat with the user in a high naturalness style. "
    "You are in duplex mode, where you can listen and speak at the same time."
)

POST_ROLL_DEFAULTS_SEC: dict[tuple[str, str], float] = {
    ("counting", "single-turn"): 20.0,
    ("counting", "interruption"): 12.0,
    ("walkthrough", "single-turn"): 35.0,
    ("walkthrough", "interruption"): 15.0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def is_filesystem_path(model_path: str) -> bool:
    expanded = Path(model_path).expanduser()
    return expanded.exists() or model_path.startswith(("/", "./", "../", "~"))


def resolve_model_identity(model_path: str) -> str:
    """Build a canonical model identity string for output reuse validation."""
    if is_filesystem_path(model_path):
        model_dir = Path(model_path).expanduser().resolve()
        parts = [str(model_dir)]
        for marker in ("model.safetensors.index.json", "config.json"):
            candidate = model_dir / marker
            if candidate.is_file():
                parts.append(f"{marker}:{sha256_file(candidate)[:16]}")
        return "|".join(parts)
    return model_path


def resolve_ref_audio_path(model_path: str, ref_audio: str | None) -> str:
    """Resolve reference audio WAV path from explicit flag, local model dir, or HF Hub."""
    if ref_audio:
        resolved = Path(ref_audio).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {resolved}")
        return str(resolved)

    if is_filesystem_path(model_path):
        model_dir = Path(model_path).expanduser().resolve()
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Local model directory not found: {model_dir}")
        candidate = model_dir / DEFAULT_REF_RELPATH
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Default reference audio missing under local model directory: {candidate}. "
                "Pass --ref-audio /path/to/reference.wav explicitly."
            )
        return str(candidate)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=model_path, filename=DEFAULT_REF_RELPATH)


def load_input_16k_f32(input_wav: Path) -> tuple[np.ndarray, float]:
    """Load mono 16kHz audio as float32 in [-1, 1], falling back to librosa resampling."""
    try:
        pcm_wav = read_pcm16_mono_wav(input_wav, expected_sample_rate=INPUT_SR)
        samples = np.frombuffer(pcm_wav.pcm, dtype="<i2").astype(np.float32) / 32768.0
        return samples, pcm_wav.duration_ms
    except ValueError:
        import librosa

        audio, _ = librosa.load(str(input_wav), sr=INPUT_SR, mono=True)
        if audio.size == 0:
            raise ValueError(f"input WAV contains no audio frames: {input_wav}")
        return audio.astype(np.float32, copy=False), len(audio) / INPUT_SR * 1000.0


def parse_interruption_bounds_ms(
    meta_path: Path, *, strict: bool = False
) -> tuple[float | None, float | None]:
    """Read interruption segment [start_ms, end_ms] from sample metadata.json."""
    if not meta_path.is_file():
        if strict:
            raise FileNotFoundError(f"Missing metadata.json for interruption mode: {meta_path}")
        return None, None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        segs = meta.get("segments") or []
        target_seg = next(
            (s for s in segs if isinstance(s, dict) and s.get("index") == 2),
            segs[1] if len(segs) >= 2 else None,
        )
        if not isinstance(target_seg, dict) or "timestamp" not in target_seg:
            if strict:
                raise ValueError(f"Missing interruption segment (index=2) in {meta_path}")
            return None, None
        ts = target_seg["timestamp"]
        start_ms = float(ts[0]) * 1000.0
        end_ms = float(ts[1]) * 1000.0
        if not (math.isfinite(start_ms) and math.isfinite(end_ms) and 0.0 <= start_ms <= end_ms):
            raise ValueError(f"Invalid interruption timestamp {ts!r} in {meta_path}")
        return start_ms, end_ms
    except Exception:
        if strict:
            raise
        return None, None


def slice_official_chunks(audio_16k: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
    """Slice 16kHz audio matching MiniCPMODuplex (1035ms first chunk, 1000ms regular chunks)."""
    first_samples = int(round(FIRST_CHUNK_MS * INPUT_SR / 1000.0))  # 16,560
    regular_samples = int(round(CHUNK_MS * INPUT_SR / 1000.0))      # 16,000
    total = len(audio_16k)
    chunks: list[tuple[np.ndarray, float, float]] = []

    if total <= first_samples:
        padded = np.zeros(first_samples, dtype=np.float32)
        padded[:total] = audio_16k
        chunks.append((padded, 0.0, FIRST_CHUNK_MS))
        return chunks

    chunks.append((audio_16k[:first_samples].copy(), 0.0, FIRST_CHUNK_MS))
    pos = first_samples
    cur_ms = FIRST_CHUNK_MS
    while pos < total:
        end = pos + regular_samples
        if end <= total:
            seg = audio_16k[pos:end].copy()
        else:
            seg = np.zeros(regular_samples, dtype=np.float32)
            seg[: total - pos] = audio_16k[pos:]
        chunks.append((seg, cur_ms, cur_ms + CHUNK_MS))
        pos = end
        cur_ms += CHUNK_MS
    return chunks


def float32_to_pcm16_bytes(wav: Any) -> bytes | None:
    import torch

    if wav is None:
        return None
    if torch.is_tensor(wav):
        arr = wav.detach().float().cpu().numpy()
    else:
        arr = np.asarray(wav, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    if arr.size == 0:
        return None
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


def sleep_until_ns(target_ns: int) -> None:
    while True:
        remaining_ns = target_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return
        if remaining_ns > 2_000_000:
            time.sleep((remaining_ns - 1_000_000) / 1_000_000_000.0)
        else:
            time.sleep(0)


def load_native_duplex(
    model_path: str,
    ref_audio_path: str,
    *,
    pass_sys_ref_audio: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    device: str = "cuda",
) -> tuple[Any, np.ndarray | None]:
    """Load MiniCPM-o 4.5 in duplex mode and run CUDA warmup."""
    import librosa
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=False,
        init_audio=True,
        init_tts=True,
        low_cpu_mem_usage=True,
    )
    model = model.eval().to(device)
    duplex = model.as_duplex()

    ref_audio_16k: np.ndarray | None = None
    if pass_sys_ref_audio and ref_audio_path:
        loaded, _ = librosa.load(ref_audio_path, sr=INPUT_SR, mono=True)
        ref_audio_16k = loaded.astype(np.float32, copy=False)

    warmup_duplex(duplex, system_prompt, ref_audio_16k, ref_audio_path)
    return duplex, ref_audio_16k


def warmup_duplex(
    duplex: Any,
    system_prompt: str,
    ref_audio_16k: np.ndarray | None,
    ref_audio_path: str,
) -> None:
    import torch

    duplex.model.reset_session(reset_token2wav_cache=False)
    duplex.prepare(
        prefix_system_prompt=system_prompt,
        ref_audio=ref_audio_16k,
        prompt_wav_path=ref_audio_path,
    )
    first_sil = np.zeros(int(round(FIRST_CHUNK_MS * INPUT_SR / 1000.0)), dtype=np.float32)
    next_sil = np.zeros(int(round(CHUNK_MS * INPUT_SR / 1000.0)), dtype=np.float32)
    duplex.streaming_prefill(audio_waveform=first_sil)
    duplex.streaming_generate()
    duplex.streaming_prefill(audio_waveform=next_sil)
    duplex.streaming_generate()
    torch.cuda.synchronize()


def write_trace_atomic(trace_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = trace_path.with_name(f".{trace_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, trace_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_single_case(
    duplex: Any,
    input_wav: Path,
    output_wav: Path,
    *,
    model_identity: str,
    seed: int,
    system_prompt: str,
    ref_audio_16k: np.ndarray | None,
    ref_audio_path: str,
    ref_audio_sha256: str,
    pass_sys_ref_audio: bool,
    mode: str,
    max_post_roll_sec: float,
    input_sha256: str,
    metadata_sha256: str | None,
) -> dict[str, Any]:
    """Stream one case in real-time wall-clock and write aligned 24kHz PCM16 WAV + trace."""
    import torch

    audio_f32, orig_dur_ms = load_input_16k_f32(input_wav)
    input_chunks = slice_official_chunks(audio_f32)

    int_start_ms: float | None = None
    int_end_ms: float | None = None
    if mode == "interruption":
        int_start_ms, int_end_ms = parse_interruption_bounds_ms(
            input_wav.parent / "metadata.json", strict=False
        )

    trace_path = output_wav.with_name(output_wav.stem + "_trace.json")
    # Clear the completion marker before starting inference.
    trace_path.unlink(missing_ok=True)

    duplex.model.reset_session(reset_token2wav_cache=False)
    duplex.prepare(
        prefix_system_prompt=system_prompt,
        ref_audio=ref_audio_16k,
        prompt_wav_path=ref_audio_path,
    )
    torch.cuda.synchronize()

    chunk_samples = int(round(CHUNK_MS * INPUT_SR / 1000.0))
    silence_chunk = np.zeros(chunk_samples, dtype=np.float32)

    received_chunks: list[ReceivedAudioChunk] = []
    units_trace: list[dict[str, Any]] = []
    pacing_max_lateness_ms = 0.0

    input_start_ns = time.monotonic_ns()
    spoke_any = False
    spoke_after_interrupt = False
    eot_after_interrupt = False
    consecutive_listen = 0

    def run_step(
        unit_idx: int, chunk: np.ndarray, start_ms: float, end_ms: float, phase: str
    ) -> dict[str, Any]:
        nonlocal pacing_max_lateness_ms, spoke_any, spoke_after_interrupt
        nonlocal eot_after_interrupt, consecutive_listen

        target_ns = input_start_ns + int(round(end_ms * 1_000_000.0))
        sleep_until_ns(target_ns)
        actual_feed_ns = time.monotonic_ns()
        lateness_ms = (actual_feed_ns - target_ns) / 1_000_000.0
        if lateness_ms > pacing_max_lateness_ms:
            pacing_max_lateness_ms = lateness_ms

        prefill_res = duplex.streaming_prefill(audio_waveform=chunk)
        gen_res = duplex.streaming_generate()
        torch.cuda.synchronize()
        received_ns = time.monotonic_ns()

        is_listen = bool(gen_res.get("is_listen", True)) if isinstance(gen_res, dict) else True
        end_of_turn = bool(gen_res.get("end_of_turn", False)) if isinstance(gen_res, dict) else False
        text = str(gen_res.get("text", "") or "") if isinstance(gen_res, dict) else ""

        pcm_bytes = None
        if not is_listen and isinstance(gen_res, dict):
            pcm_bytes = float32_to_pcm16_bytes(gen_res.get("audio_waveform"))
            if pcm_bytes:
                received_chunks.append(ReceivedAudioChunk(received_ns=received_ns, pcm=pcm_bytes))

        if not is_listen:
            spoke_any = True
            consecutive_listen = 0
            if int_end_ms is not None and end_ms >= int_end_ms:
                spoke_after_interrupt = True
                eot_after_interrupt = bool(end_of_turn)
        else:
            consecutive_listen += 1

        units_trace.append(
            {
                "unit": unit_idx,
                "phase": phase,
                "media_start_ms": round(start_ms, 1),
                "media_end_ms": round(end_ms, 1),
                "feed_elapsed_ms": round((actual_feed_ns - input_start_ns) / 1_000_000.0, 2),
                "received_elapsed_ms": round((received_ns - input_start_ns) / 1_000_000.0, 2),
                "lateness_ms": round(lateness_ms, 2),
                "prefill_ok": bool(prefill_res.get("success", True)) if isinstance(prefill_res, dict) else True,
                "is_listen": is_listen,
                "end_of_turn": end_of_turn,
                "text": text,
                "audio_bytes": len(pcm_bytes) if pcm_bytes else 0,
                "cost_llm": round(float(gen_res.get("cost_llm", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
                "cost_tts": round(float(gen_res.get("cost_tts", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
                "cost_token2wav": round(float(gen_res.get("cost_token2wav", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
                "cost_all": round(float(gen_res.get("cost_all", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
            }
        )
        return {
            "is_listen": is_listen,
            "end_of_turn": end_of_turn,
            "text": text,
        }

    # Stream input chunks at their scheduled times.
    unit_idx = 0
    last_end_ms = 0.0
    for chunk, start_ms, end_ms in input_chunks:
        run_step(unit_idx, chunk, start_ms, end_ms, phase="input")
        unit_idx += 1
        last_end_ms = end_ms

    # Feed silence until the response ends or the post-roll budget is reached.
    max_post_chunks = int(round(max_post_roll_sec * 1000.0 / CHUNK_MS))
    last_eot = bool(units_trace and units_trace[-1]["end_of_turn"])
    for _ in range(max_post_chunks):
        if mode == "single-turn":
            if spoke_any and (last_eot or consecutive_listen >= 4):
                break
        else:
            if eot_after_interrupt:
                break
            if spoke_after_interrupt and consecutive_listen >= 4:
                break
            if not spoke_after_interrupt and consecutive_listen >= 6:
                break

        start_ms = last_end_ms
        end_ms = start_ms + float(CHUNK_MS)
        res = run_step(unit_idx, silence_chunk, start_ms, end_ms, phase="post_roll")
        unit_idx += 1
        last_end_ms = end_ms
        last_eot = res["end_of_turn"]

    # Write aligned audio and the completion trace.
    aligned = build_aligned_audio(
        received_chunks,
        input_start_ns,
        OUTPUT_SR,
        GAP_TOLERANCE_MS,
    )
    pcm_out = aligned.pcm
    if not pcm_out:
        pcm_out = b"\x00" * (int(OUTPUT_SR * 0.1) * 2)
    write_pcm16_mono_wav_atomic(output_wav, pcm_out, OUTPUT_SR)
    first_voiced_ms, last_voiced_ms = find_voiced_bounds_ms(pcm_out, OUTPUT_SR)

    summary = {
        "completed": True,
        "model": "MiniCPM-o-4_5",
        "model_identity": model_identity,
        "seed": seed,
        "max_post_roll_sec": max_post_roll_sec,
        "mode": mode,
        "system_prompt": system_prompt,
        "pass_sys_ref_audio": pass_sys_ref_audio,
        "ref_audio_sha256": ref_audio_sha256,
        "input_sha256": input_sha256,
        "metadata_sha256": metadata_sha256,
        "input_wav": str(input_wav),
        "output_wav": str(output_wav),
        "input_original_duration_ms": round(orig_dur_ms, 2),
        "interrupt_start_ms": int_start_ms,
        "interrupt_end_ms": int_end_ms,
        "total_units": unit_idx,
        "received_audio_chunks": len(received_chunks),
        "aligned_audio_duration_ms": round(len(pcm_out) / 2 / OUTPUT_SR * 1000.0, 2),
        "first_received_chunk_ms": None if aligned.first_chunk_ms is None else round(aligned.first_chunk_ms, 2),
        "first_voiced_ms": None if first_voiced_ms is None else round(first_voiced_ms, 2),
        "last_voiced_ms": None if last_voiced_ms is None else round(last_voiced_ms, 2),
        "inserted_timeline_silence_ms": round(aligned.inserted_silence_samples / OUTPUT_SR * 1000.0, 2),
        "max_inserted_gap_ms": round(aligned.max_inserted_gap_ms, 2),
        "pacing_max_lateness_ms": round(pacing_max_lateness_ms, 2),
        "full_text": "".join(u["text"] for u in units_trace),
        "units": units_trace,
    }
    write_trace_atomic(trace_path, summary)
    return summary
