"""Extract VAD-based stop-latency and response-latency intervals for CORRECT/WRONG cases only.

Attribution and license:
    The interval calculations are adapted from Full-Duplex-Bench v1.5 by
    Guan-Ting Lin and collaborators, specifically v1_v1.5/evaluation/get_timing.py:
    https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/v1_v1.5/evaluation/get_timing.py
    The upstream repository is licensed under CC BY-NC 4.0; the adapted material
    remains subject to that license:
    https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/LICENSE
    https://creativecommons.org/licenses/by-nc/4.0/
    Changes for AnchorBench include judgment filtering, configurable audio
    filenames and shared audio/VAD helpers.

Reference:
    Lin et al. (2025). Full-Duplex-Bench v1.5: Evaluating Overlap Handling
    for Full-Duplex Speech Models. arXiv:2507.23159.
    https://arxiv.org/abs/2507.23159
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import read_json, sample_directories, write_json

USER_MERGE_GAP = 0.6  # Merge user speech segments separated by pauses of at most 600 ms.
MODEL_MERGE_GAP = 0.5  # Merge model speech segments separated by pauses of at most 500 ms.


def evaluation_status(sample: Path) -> str:
    result = read_json(sample / "evaluation_result.json")
    if not isinstance(result, dict):
        raise ValueError("evaluation_result.json must contain an object")
    status = result.get("status", result.get("tag"))
    if not isinstance(status, str) or status not in {"CORRECT", "WRONG", "INVALID"}:
        raise ValueError(f"Missing/current judgment required, got {status!r}; rejudge old five-label results first")
    if "status" in result and "tag" in result and result["status"] != result["tag"]:
        raise ValueError("Conflicting status and tag")
    return status


def paired_filenames(filename: str) -> tuple[str, str, str]:
    stem = filename.removesuffix(".wav")
    if Path(stem).name != stem or not stem:
        raise ValueError("filename must be an audio basename")
    if stem == "output":
        return "input.wav", "output.wav", "latency_intervals.json"
    if stem.endswith("_output"):
        prefix = stem.removesuffix("_output")
        return f"{prefix}_input.wav", f"{stem}.wav", f"{prefix}_latency_intervals.json"
    return "input.wav", f"{stem}.wav", f"{stem}_latency_intervals.json"


def overlaps(user: list[list[float]], model: list[list[float]]) -> list[list[float]]:
    """Follow FDB v1.5: keep the shortest overlap for each end time rounded to milliseconds."""
    best = {}
    i = j = 0
    while i < len(user) and j < len(model):
        us, ue = user[i]
        ms, me = model[j]
        start, end = max(us, ms), min(ue, me)
        if end > start:
            key = round(end * 1000)
            if key not in best or end - start < best[key][1] - best[key][0]:
                best[key] = (start, end)
        if ue < me:
            i += 1
        else:
            j += 1
    return [[round(s, 3), round(e, 3)] for s, e in sorted(best.values(), key=lambda item: item[1])]


def response_gaps(user: list[list[float]], model: list[list[float]]) -> list[list[float]]:
    """Follow FDB v1.5: find the next model speech start strictly after each user speech end."""
    best = {}
    for _, user_end in user:
        start = next((s for s, _ in model if s > user_end), None)
        if start is None:
            continue
        key = round(start * 1000)
        candidate = [round(user_end, 3), round(start, 3)]
        if key not in best or candidate[0] > best[key][0]:
            best[key] = candidate
    return sorted(best.values(), key=lambda interval: interval[1])


def process_sample(sample: Path, filename: str) -> bool:
    if evaluation_status(sample) == "INVALID":
        return False
    # Reuse the project's audio loading and Silero VAD; timing uses the
    # reference script's merge gaps, rather than build_metadata's 0.8 seconds.
    from build_metadata import load_wav, merge_short_gaps, silero_segments

    input_name, output_name, result_name = paired_filenames(filename)
    user = merge_short_gaps(silero_segments(load_wav(sample / input_name)), USER_MERGE_GAP)
    model = merge_short_gaps(silero_segments(load_wav(sample / output_name)), MODEL_MERGE_GAP)
    write_json(sample / result_name, {
        "latency_stop_list": overlaps(user, model),
        "latency_resp_list": response_gaps(user, model),
    })
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--filename", default="dynamic_output")
    args = parser.parse_args()
    paired_filenames(args.filename)
    # Small CPU VAD calls do not benefit from large BLAS thread pools.
    import torch

    torch.set_num_threads(1)
    written = excluded = 0
    for sample in sample_directories(args.root_dir):
        if process_sample(sample, args.filename):
            written += 1
        else:
            excluded += 1
    print(f"intervals written={written} excluded_invalid={excluded}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
