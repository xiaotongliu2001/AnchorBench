from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import socketio
import soundfile as sf
import torch
import torchaudio.functional as AF
import urllib3

FRAME_MS = 30
SEND_SR = 16_000
RECV_SR = 24_000
TX_SAMP = int(SEND_SR * FRAME_MS / 1000)
RX_SAMP = int(RECV_SR * FRAME_MS / 1000)
RX_BYTES = RX_SAMP * 2

warnings.filterwarnings("ignore", category=urllib3.exceptions.InsecureRequestWarning)


def mono(sig: np.ndarray) -> np.ndarray:
    return sig if sig.ndim == 1 else sig.mean(axis=1)


def resample_int16(sig: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return sig.astype(np.int16, copy=False)
    wav = torch.from_numpy(sig.astype(np.float32) / 32768).unsqueeze(0)
    wav_rs = AF.resample(wav, orig_sr, target_sr)
    return (wav_rs.squeeze().numpy() * 32768).astype(np.int16)


def chunks(sig: np.ndarray, frame_len: int) -> list[np.ndarray]:
    pad = (-len(sig)) % frame_len
    if pad:
        sig = np.concatenate([sig, np.zeros(pad, dtype=sig.dtype)])
    return [sig[i : i + frame_len] for i in range(0, len(sig), frame_len)]


def compact_json(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))



class FreezeOmniClient:
    def __init__(self, server_ip: str, inp: Path, out: Path, flush_seconds: float, max_extra_seconds: float):
        self.server_ip = server_ip
        self.inp = inp
        self.out = out
        self.log_path = out.parent / "server_log.txt"
        self.flush_seconds = flush_seconds
        self.max_extra_seconds = max_extra_seconds
        self.audio_q = queue.Queue()
        self.audio_lock = threading.Lock()
        self.stop_events = 0
        self.discarded_queued_bytes = 0
        self.discarded_pending_bytes = 0
        self.log_q = queue.Queue()
        self.log_lines = []
        self.pending = bytearray()
        self.muted = False
        self.completed = False
        self.rejected = False
        self.failure_reason = ""
        self.termination_reason = "incomplete"
        self.timing = {}
        self.received_bytes = 0
        self.max_pending_bytes = 0

        self.sio = socketio.Client(
            ssl_verify=False,
            reconnection=False,
        )
        self.sio.on("connect", self._on_connect)
        self.sio.on("disconnect", self._on_disconnect)
        self.sio.on("audio", self._on_audio)
        self.sio.on("server_log", self._on_server_log)
        self.sio.on("stop_tts", self._on_stop_tts)
        self.sio.on("too_many_users", self._on_too_many)

    def _on_connect(self):
        print(f"[SIO] connected: {self.inp}", flush=True)
        try:
            asyncio.run(self._stream())
        except Exception as exc:
            # Socket.IO callbacks run on a background thread; propagate failure to run().
            self.failure_reason = f"{type(exc).__name__}: {exc}"
            self.termination_reason = "stream_error"
            import traceback

            traceback.print_exc()
            self.sio.disconnect()

    def _on_disconnect(self):
        print("[SIO] disconnected", flush=True)

    def _on_audio(self, data: bytes):
        with self.audio_lock:
            self.received_bytes += len(data)
            self.audio_q.put(data)
            self.muted = False

    def _on_server_log(self, data):
        self.log_q.put(str(data))

    def _on_stop_tts(self):
        # Clear both buffers atomically with audio receipt and frame extraction.
        with self.audio_lock:
            self.stop_events += 1
            self.discarded_pending_bytes += len(self.pending)
            self.pending.clear()
            while True:
                try:
                    self.discarded_queued_bytes += len(self.audio_q.get_nowait())
                except queue.Empty:
                    break
            self.muted = True

    def _on_too_many(self, *_, **__):
        if not self.completed:
            self.rejected = True
            self.failure_reason = "too_many_users"
        self.sio.disconnect()

    def _drain_logs(self):
        while not self.log_q.empty():
            self.log_lines.append(self.log_q.get())

    def _write_log(self):
        self._drain_logs()
        self.out.parent.mkdir(parents=True, exist_ok=True)
        log_path = self.log_path
        if self.log_lines:
            log_path.write_text("\n".join(self.log_lines) + "\n", encoding="utf-8")
        elif not log_path.exists():
            log_path.write_text(
                "No server_log events were received by the client. "
                "If this file only contains this line, restart the Freeze-Omni server "
                "so server-side log_path writing is enabled.\n",
                encoding="utf-8",
            )

    async def _stream(self):
        wav, sr = sf.read(self.inp, dtype="int16")
        wav = resample_int16(mono(wav), sr, SEND_SR)
        tx_frames = chunks(wav, TX_SAMP)
        frames_written = 0

        self.out.parent.mkdir(parents=True, exist_ok=True)
        with sf.SoundFile(self.out, "w", samplerate=RECV_SR, channels=1, subtype="PCM_16") as fout:
            self.sio.emit("log_path", str(self.log_path))
            self.sio.emit("recording-started")
            frame_dur = FRAME_MS / 1000.0
            silence_frame = np.zeros(TX_SAMP, dtype=np.int16)
            started = time.monotonic()
            next_frame = started
            max_lateness = 0.0

            async def pace():
                nonlocal next_frame, max_lateness
                next_frame += frame_dur
                max_lateness = max(max_lateness, time.monotonic() - next_frame)
                await asyncio.sleep(max(0.0, next_frame - time.monotonic()))

            for frame in tx_frames:
                self.sio.emit("audio", compact_json({"audio": list(frame.tobytes()), "sample_rate": SEND_SR}))
                self._drain_logs()
                with self.audio_lock:
                    while not self.audio_q.empty():
                        self.pending.extend(self.audio_q.get())
                    self.max_pending_bytes = max(self.max_pending_bytes, len(self.pending))

                    chunk = b"" if self.muted else self.pending[:RX_BYTES]
                    self.pending = self.pending[RX_BYTES:]
                    if len(chunk) < RX_BYTES:
                        chunk += b"\x00" * (RX_BYTES - len(chunk))
                fout.write(np.frombuffer(chunk, dtype=np.int16))
                frames_written += 1
                await pace()

            with self.audio_lock:
                received_tts = bool(self.pending)
            first_tts_deadline = time.monotonic() + max(self.flush_seconds, 5.0)
            quiet_until = time.monotonic() + self.flush_seconds
            hard_stop = time.monotonic() + self.max_extra_seconds
            self.termination_reason = "tail_limit"
            while time.monotonic() < hard_stop:
                self.sio.emit("audio", compact_json({"audio": list(silence_frame.tobytes()), "sample_rate": SEND_SR}))
                self._drain_logs()
                with self.audio_lock:
                    while not self.audio_q.empty():
                        self.pending.extend(self.audio_q.get())
                        received_tts = True
                        quiet_until = time.monotonic() + self.flush_seconds
                    self.max_pending_bytes = max(self.max_pending_bytes, len(self.pending))
                    if (
                        not self.pending
                        and time.monotonic() >= quiet_until
                        and (received_tts or time.monotonic() >= first_tts_deadline)
                    ):
                        self.termination_reason = "quiet"
                        break
                    chunk = b"" if self.muted else self.pending[:RX_BYTES]
                    self.pending = self.pending[RX_BYTES:]
                    if len(chunk) < RX_BYTES:
                        chunk += b"\x00" * (RX_BYTES - len(chunk))
                fout.write(np.frombuffer(chunk, dtype=np.int16))
                frames_written += 1
                await pace()

            self.timing = {"audio_seconds": frames_written * frame_dur,
                           "stream_wall_seconds": time.monotonic() - started,
                           "max_frame_lateness_seconds": max_lateness,
                           "input_seconds": len(wav) / SEND_SR,
                           "received_audio_seconds": self.received_bytes / (RECV_SR * 2),
                           "pending_audio_seconds": len(self.pending) / (RECV_SR * 2),
                           "max_pending_audio_seconds": self.max_pending_bytes / (RECV_SR * 2),
                           "stop_events": self.stop_events,
                           "discarded_queued_audio_seconds": self.discarded_queued_bytes / (RECV_SR * 2),
                           "discarded_pending_audio_seconds": self.discarded_pending_bytes / (RECV_SR * 2)}

        self._write_log()
        self.completed = True
        print(f"[DONE] {self.out} | input={len(wav) / SEND_SR:.2f}s output={sf.info(self.out).duration:.2f}s")
        self.sio.disconnect()

    def run(self, wait_timeout: float) -> bool:
        url = f"https://{self.server_ip}"
        try:
            self.sio.connect(url, transports=["websocket"], wait_timeout=wait_timeout)
            self.sio.wait()
            if self.sio.connected:
                self.sio.disconnect()
        except KeyboardInterrupt:
            if self.sio.connected:
                self.sio.disconnect()
            raise
        except Exception as exc:
            print(f"[ERR] {self.inp}: {exc}", file=sys.stderr, flush=True)
            self.failure_reason = f"{type(exc).__name__}: {exc}"
            if self.sio.connected:
                self.sio.disconnect()
        self._write_log()
        return self.completed and not self.rejected
