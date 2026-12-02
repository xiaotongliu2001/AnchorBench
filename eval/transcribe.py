"""Transcribe audio files with Parakeet ASR and save text with word-level timestamps as JSON.

Attribution and license:
    Adapted from Full-Duplex-Bench's v1_v1.5/get_transcript/asr.py by
    Guan-Ting Lin and collaborators:
    https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/v1_v1.5/get_transcript/asr.py
    The upstream repository is licensed under CC BY-NC 4.0; the adapted material
    remains subject to that license:
    https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/LICENSE
    https://creativecommons.org/licenses/by-nc/4.0/
    Changes for AnchorBench include optional local checkpoint loading,
    automatic temporary-file cleanup, and atomic JSON output.
    The ASR model used here is NVIDIA's nvidia/parakeet-tdt-0.6b-v2:
    https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2

Reference:
    Lin et al. (2025). Full-Duplex-Bench v1.5: Evaluating Overlap Handling
    for Full-Duplex Speech Models. arXiv:2507.23159.
    https://arxiv.org/abs/2507.23159
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from common import load_environment, sample_directories, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path, help="Directory containing numbered sample folders")
    parser.add_argument("--audio-name", required=True, help="Exact filename, e.g. clean_output.wav")
    parser.add_argument("--model-path", type=Path, help="Optional local Parakeet .nemo checkpoint")
    args = parser.parse_args()
    load_environment()
    samples = sample_directories(args.root_dir)
    paths = [sample / args.audio_name for sample in samples]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    import nemo.collections.asr as nemo_asr
    import soundfile as sf

    if args.model_path:
        model = nemo_asr.models.ASRModel.restore_from(str(args.model_path)).cuda()
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2").cuda()
    for path in paths:
        audio, rate = sf.read(path, always_2d=True)
        with tempfile.TemporaryDirectory() as temporary:
            mono = Path(temporary) / "mono.wav"
            sf.write(mono, audio.mean(axis=1), rate)
            hypothesis = model.transcribe([str(mono)], timestamps=True)[0]
        chunks = [
            {"text": word["word"], "timestamp": [word["start"], word["end"]]} for word in hypothesis.timestamp["word"]
        ]
        write_json(path.with_suffix(".json"), {"text": " ".join(c["text"] for c in chunks).strip(), "chunks": chunks})
        print(f"Transcribed {path}", flush=True)


if __name__ == "__main__":
    main()
