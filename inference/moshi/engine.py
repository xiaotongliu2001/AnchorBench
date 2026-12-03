"""Stream benchmark audio to the official Moshi WebSocket server."""

# Adapted from the Full-Duplex-Bench Moshi client:
# https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/v1_v1.5/model_inference/moshi/inference.py
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import sphn
import torch
import torchaudio.functional as AF
import websockets


SEND_SR = 24_000
FRAME_SMP = 1_920
SKIP_FRAMES = 1
FRAME_SEC = FRAME_SMP / SEND_SR
END_SILENCE_SEC = 1.5
MAX_TAIL_SEC = 30.0
SPEECH_RMS = 0.01


def _mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(axis=1)


def _resample(x: np.ndarray, sr: int, tgt: int) -> np.ndarray:
    if sr == tgt:
        return x
    y = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
    y = AF.resample(y, sr, tgt)[0].numpy()
    return y


def _chunk(sig: np.ndarray) -> list[np.ndarray]:
    pad = (-len(sig)) % FRAME_SMP
    if pad:
        sig = np.concatenate([sig, np.zeros(pad, sig.dtype)])
    return [sig[i : i + FRAME_SMP] for i in range(0, len(sig), FRAME_SMP)]


class MoshiFileClient:
    def __init__(self, ws_url: str, inp: Path, out: Path) -> None:
        self.url, self.inp, self.out = ws_url, inp, out
        self.termination_reason = "connection_closed"

        sig, sr = sf.read(inp, dtype="float32")
        mono = _mono(sig)
        if not mono.size:
            raise ValueError("Empty input audio")
        self.sig24 = _resample(mono, sr, SEND_SR)
        self.writer = sphn.OpusStreamWriter(SEND_SR)
        self.reader = sphn.OpusStreamReader(SEND_SR)
        self.input_done = asyncio.Event()
        self.response_done = asyncio.Event()

    # ---------------- sender ----------------
    async def _send(self, ws: Any) -> None:
        for frame in _chunk(self.sig24):
            pkt0 = self.writer.append_pcm(frame.astype(np.float32))
            if isinstance(pkt0, (bytes, bytearray)):
                await ws.send(b"\x01" + pkt0)
            await asyncio.sleep(FRAME_SEC)

        self.input_done.set()
        silence = np.zeros(FRAME_SMP, dtype=np.float32)
        max_tail_frames = int(MAX_TAIL_SEC / FRAME_SEC)
        for _ in range(max_tail_frames):
            if self.response_done.is_set():
                break
            pkt0 = self.writer.append_pcm(silence)
            if isinstance(pkt0, (bytes, bytearray)) and pkt0:
                await ws.send(b"\x01" + pkt0)
            await asyncio.sleep(FRAME_SEC)
        self.termination_reason = "response_silence" if self.response_done.is_set() else "tail_limit"
        await ws.close()

    # ---------------- receiver ----------------
    async def _recv(self, ws: Any) -> None:
        first_pcm_seen = False
        response_started = False
        silent_samples = 0
        end_silence_samples = int(END_SILENCE_SEC * SEND_SR)

        with sf.SoundFile(
            self.out, "w", samplerate=SEND_SR, channels=1, subtype="PCM_16"
        ) as fout:
            async for msg in ws:
                if not msg or msg[0] not in (1, 2):
                    continue
                kind, payload = msg[0], msg[1:]

                if kind == 1:  # Audio payload.
                    pcm = self.reader.append_bytes(payload)
                    if pcm is None or pcm.size == 0:
                        continue
                    if not first_pcm_seen:
                        pad = SKIP_FRAMES * FRAME_SMP
                        fout.write(np.zeros(pad, dtype=np.int16))
                        first_pcm_seen = True
                    fout.write(pcm)

                    if self.input_done.is_set():
                        rms = float(np.sqrt(np.mean(np.square(pcm))))
                        if rms >= SPEECH_RMS:
                            response_started = True
                            silent_samples = 0
                        elif response_started:
                            silent_samples += pcm.size
                            if silent_samples >= end_silence_samples:
                                self.response_done.set()
                else:
                    print("[TEXT]", payload.decode(errors="ignore"))

    async def _run(self) -> None:
        async with websockets.connect(self.url, max_size=None) as ws:
            first = await asyncio.wait_for(ws.recv(), timeout=60.0)
            if first != b"\x00":
                raise RuntimeError("Unexpected Moshi handshake")

            await asyncio.gather(self._send(ws), self._recv(ws))
        print("[DONE]", self.inp)

    def run(self) -> None:
        asyncio.run(self._run())
        if not self.input_done.is_set():
            raise RuntimeError("Connection closed before input finished")
