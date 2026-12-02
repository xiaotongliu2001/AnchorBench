#!/usr/bin/env bash
# Transcribe clean responses, build speech metadata, and generate dynamic inputs.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash $0 ROOT_DIR counting|walkthrough [get_dynamic_input.py options]" >&2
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
# clean_output.wav must already exist in each numbered sample directory.
python "$script_dir/transcribe.py" "$root_dir" --audio-name clean_output.wav
python "$script_dir/build_metadata.py" "$root_dir" --source clean_output
python "$script_dir/get_dynamic_input.py" "$root_dir" --task "$task" "$@"
