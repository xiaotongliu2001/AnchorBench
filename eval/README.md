# AnchorBench Evaluation

This directory contains evaluation scripts for AnchorBench.

Run all commands below from the **`Anchor_Bench/` project root**. The positional `root_dir` argument is a dataset directory containing numbered case subdirectories such as `1/`, `2/`, and `3/`.

## 1. Setup

### Dependencies

Create and activate the `anchorbench` Conda environment with Python 3.10, then install the dependencies, including PyTorch and torchaudio with CUDA 12.8:

```bash
conda create -n anchorbench python=3.10
conda activate anchorbench
pip install -r eval/requirements-audio.txt
```

### Judge configuration

Create a `.env` file in the `Anchor_Bench/` project root and configure the judge as follows; see [`.env.example`](../.env.example):

```dotenv
JUDGE_API_KEY=your_openai_api_key
JUDGE_BASE_URL=https://api.openai.com/v1
JUDGE_MODEL=gpt-6.2-sol
JUDGE_MAX_TOKENS=5096
JUDGE_TIMEOUT=120
```

## 2. Full Workflow from Audio

Because systems may differ in content, speaking rate, and buffering, the runtime interruption point is calibrated against each system's generated speech.

The processing order is:

```text
clean_input.wav → model inference → clean_output.wav
  → ASR + VAD → clean_output_metadata.json
  → insert interrupt.wav → dynamic_input.wav + updated metadata.json
  → model inference → dynamic_output.wav
  → ASR (+ VAD segmentation) → anchoring evaluation and latency calculation
```

### A. Download datasets

Download the Counting and Walkthrough datasets from
[AnchorBench-Data on Hugging Face](https://huggingface.co/datasets/Colachicken/AnchorBench-Data/tree/main).
Run the following commands from the `Anchor_Bench/` project root:

```bash
pip install -U huggingface_hub
hf download Colachicken/AnchorBench-Data --repo-type dataset --local-dir datasets
```

Expected directory layout:

```text
Anchor_Bench/
└── datasets/
    ├── anchor_counting/
    │   ├── 1/
    │   │   ├── clean_input.wav
    │   │   ├── interrupt.wav
    │   │   └── metadata.json
    │   └── ...
    └── anchor_walkthrough/
        ├── 1/
        │   ├── clean_input.wav
        │   ├── interrupt.wav
        │   └── metadata.json
        └── ...
```

### B. Prepare working directories

Prepare an evaluation directory for each model and share `clean_input.wav` and `interrupt.wav` through symbolic links:

```bash
for sample in datasets/anchor_{counting,walkthrough}/[0-9]*; do
    target="Evaluation/model_under_test/${sample#datasets/}"
    mkdir -p "$target"
    ln -sr "$sample/clean_input.wav" "$sample/interrupt.wav" "$target/"
    cp -n "$sample/metadata.json" "$target/"
done
```

Replace `model_under_test` with the model name.

### C. Clean inference and transcription

Run inference on `clean_input.wav` to generate `clean_output.wav` using the corresponding [inference scripts](../inference/), then transcribe and segment the response:

```bash
# Counting
python eval/transcribe.py Evaluation/model_under_test/anchor_counting --audio-name clean_output.wav
python eval/build_metadata.py Evaluation/model_under_test/anchor_counting --source clean_output

# Walkthrough
python eval/transcribe.py Evaluation/model_under_test/anchor_walkthrough --audio-name clean_output.wav
python eval/build_metadata.py Evaluation/model_under_test/anchor_walkthrough --source clean_output
```

### D. Construct dynamic inputs

Construct `dynamic_input.wav` by placing the interruption according to the clean response duration and update `metadata.json` with the resulting timestamps:

```bash
# Counting
python eval/get_dynamic_input.py Evaluation/model_under_test/anchor_counting --task counting

# Walkthrough
python eval/get_dynamic_input.py Evaluation/model_under_test/anchor_walkthrough --task walkthrough
```

### E. Dynamic inference and transcription

Run inference on `dynamic_input.wav` to generate `dynamic_output.wav`, then prepare the transcripts and metadata below.

For Counting, transcribe both input and output audio:

```bash
# Counting
python eval/transcribe.py Evaluation/model_under_test/anchor_counting --audio-name dynamic_input.wav
python eval/transcribe.py Evaluation/model_under_test/anchor_counting --audio-name dynamic_output.wav
```

For Walkthrough, transcribe dynamic_output.wav in the Walkthrough working directory, then generate the speech-segment metadata required for scoring:

```bash
# Walkthrough
python eval/transcribe.py Evaluation/model_under_test/anchor_walkthrough --audio-name dynamic_output.wav
python eval/build_metadata.py Evaluation/model_under_test/anchor_walkthrough --source dynamic_output
```

## 3. Dataset Layout and Input Formats

### Per-case files

After inference and audio processing, a working directory typically contains:

```text
Evaluation/model_under_test/anchor_counting/
├── 1/
│   ├── clean_input.wav              # First user question on the input timeline
│   ├── interrupt.wav                # Interruption utterance
│   ├── clean_output.wav             # Model response to the clean input
│   ├── clean_output.json            # Word-aligned clean response transcript
│   ├── clean_output_metadata.json   # Clean response speech segments
│   ├── dynamic_input.wav            # Input with the interruption inserted
│   ├── metadata.json                # Dynamic input text and segment timestamps
│   ├── dynamic_input.json           # Word-aligned dynamic input, used by counting
│   ├── dynamic_output.wav           # Model response to the dynamic input
│   └── dynamic_output.json          # Word-aligned dynamic response
└── 2/
```

Walkthrough uses the same per-case layout, except that `dynamic_input.json` is
not required and `dynamic_output_metadata.json` is generated from
`dynamic_output.json` for scoring.

The `clean_` prefix denotes a run without user interruption. The `dynamic_` prefix denotes a run in which the user interruption is inserted during the model response.

### `counting`: word-aligned transcripts

The `counting` task reads `dynamic_input.json` and `dynamic_output.json` by default. Both use this format:

```json
{
  "text": "one two three",
  "chunks": [
    {"text": "one", "timestamp": [2.1, 2.4]},
    {"text": "two", "timestamp": [2.5, 2.8]},
    {"text": "three", "timestamp": [2.9, 3.3]}
  ]
}
```

### `walkthrough`: speech segments

The `walkthrough` task reads `metadata.json` and `dynamic_output_metadata.json` directly. Example input metadata:

```json
{
  "text": "Explain the four steps. Which step were you explaining?",
  "segments": [
    {"index": 1, "text": "Explain the four steps.", "timestamp": [0.1, 2.0]},
    {"index": 2, "text": "Which step were you explaining?", "timestamp": [8.0, 10.0]}
  ],
  "segment_gap": [6.0]
}
```

## 4. Score Existing Transcripts

```bash
# Counting
python eval/evaluate.py Evaluation/model_under_test/anchor_counting --task counting

# Walkthrough
python eval/evaluate.py Evaluation/model_under_test/anchor_walkthrough --task walkthrough
```


### Optional arguments

| Argument | Purpose | Default |
| --- | --- | --- |
| `--workers` | Number of concurrent case requests | `4` |
| `--retries` | Additional attempts after request or response-parsing failures | `2` |

`root_dir` and `--task counting|walkthrough` are required. Use `--help` to display the CLI.

### Evaluation outputs

Per-case results are saved in their original case directories, and the summary is saved in the dataset directory:

```text
Evaluation/model_under_test/anchor_counting/
├── 1/
│   └── evaluation_result.json
├── 2/
│   └── evaluation_result.json
└── summary.json
```

`summary.json` contains category counts, completion status, the number of valid cases, and anchoring accuracy (ACC).

Example summary using synthetic counts:

```json
{
  "total": 6,
  "category_counts": {
    "CORRECT": 2,
    "WRONG": 1,
    "INVALID": 3
  },
  "complete": true,
  "correct": 2,
  "valid_cases": 3,
  "accuracy": 0.6666666666666666
}
```

`INVALID` covers missing or unjudgeable answers to the interruption, including
incoherent or inconsistent responses. ACC is `correct / (total - INVALID)`.

## 5. Latency

After scoring, calculate latency for `CORRECT` and `WRONG` cases. `INVALID`
cases are excluded.

```bash
# Counting
python eval/get_timing.py Evaluation/model_under_test/anchor_counting
python eval/compute_latency.py Evaluation/model_under_test/anchor_counting

# Walkthrough
python eval/get_timing.py Evaluation/model_under_test/anchor_walkthrough
python eval/compute_latency.py Evaluation/model_under_test/anchor_walkthrough
```

By default, `get_timing.py` reads `dynamic_input.wav` and `dynamic_output.wav`
and writes `dynamic_latency_intervals.json` in each included case directory.
`compute_latency.py` reads these interval files and writes
`dynamic_latency_summary.json` in the dataset directory.
