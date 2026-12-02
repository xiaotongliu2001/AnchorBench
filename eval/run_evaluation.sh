#!/usr/bin/env bash
# Transcribe dynamic responses, score anchors, and calculate latency.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash $0 ROOT_DIR counting|walkthrough [evaluate.py options]" >&2
    exit 2
fi

root_dir="$1"
task="$2"
shift 2
case "$task" in
    counting|walkthrough) ;;
    *) echo "Unsupported task: $task (expected counting or walkthrough)" >&2; exit 2 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Activate the anchorbench environment before running this script.
# dynamic_output.wav must already exist in each numbered sample directory.
if [[ "$task" == "counting" ]]; then
    python "$script_dir/transcribe.py" "$root_dir" --audio-name dynamic_input.wav
fi
python "$script_dir/transcribe.py" "$root_dir" --audio-name dynamic_output.wav
if [[ "$task" == "walkthrough" ]]; then
    python "$script_dir/build_metadata.py" "$root_dir" --source dynamic_output
fi
python "$script_dir/evaluate.py" "$root_dir" --task "$task" "$@"
python "$script_dir/get_timing.py" "$root_dir"
python "$script_dir/compute_latency.py" "$root_dir"
