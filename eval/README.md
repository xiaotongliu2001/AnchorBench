# AnchorSpeech-test Evaluation

This directory contains evaluation scripts for AnchorSpeech-test.

Run all commands below from the **`Anchor_Bench/` project root**. The positional `root_dir` argument is a dataset directory containing numbered case subdirectories such as `1/`, `2/`, and `3/`.

## 1. Setup

### Dependencies

Use Python 3.10, as tested in the `full-duplex-bench` environment, and install the dependencies, including PyTorch and torchaudio with CUDA 12.8:

```bash
pip install -r eval/requirements-audio.txt
```

### Judge configuration

The paper uses GPT-5.6-Terra to judge the post-interruption response. Configure the judge in `Anchor_Bench/.env`; see [`.env.example`](../.env.example):

```dotenv
JUDGE_API_KEY=your_judge_key
JUDGE_BASE_URL=https://your-compatible-endpoint/v1
JUDGE_MODEL=your_judge_model
JUDGE_MAX_TOKENS=5096
JUDGE_TIMEOUT=120
```

## 2. Full Workflow from Audio

Because systems may differ in content, speaking rate, and buffering, the runtime interruption point is calibrated against each system's generated speech. The following workflow uses `anchor_count` as an example; prepare a separate working copy for each model:

```bash
mkdir -p Evaluation/my_model
cp -a datasets/anchor_count Evaluation/my_model/anchor_count
```

The processing order is:

```text
clean_input.wav → model inference → clean_output.wav
  → ASR + VAD → clean_output_metadata.json
  → insert interrupt.wav → dynamic_input.wav + updated metadata.json
  → model inference → dynamic_output.wav
  → ASR → anchoring evaluation
```

### A. Clean inference and transcription

Use the appropriate [inference adapter](../inference/) to generate `clean_output.wav` from `clean_input.wav`, then transcribe and segment the clean response:

```bash
python eval/transcribe.py Evaluation/my_model/anchor_count --audio-name clean_output.wav
python eval/build_metadata.py Evaluation/my_model/anchor_count --source clean_output
```

### B. Construct dynamic inputs

Construct `dynamic_input.wav` by placing the interruption according to the clean response duration and update `metadata.json` with the resulting timestamps:

```bash
python eval/get_dynamic_input.py Evaluation/my_model/anchor_count --task count
```

### C. Dynamic inference and transcription

Run inference on `dynamic_input.wav` to generate `dynamic_output.wav`, then transcribe both audio files for evaluation:

```bash
python eval/transcribe.py Evaluation/my_model/anchor_count --audio-name dynamic_input.wav
python eval/transcribe.py Evaluation/my_model/anchor_count --audio-name dynamic_output.wav
```

Once the transcripts are ready, follow Section 4 to run evaluation.

## 3. Dataset Layout and Input Formats

### Per-case files

After inference and audio processing, a working directory typically contains:

```text
Evaluation/my_model/anchor_count/
├── 1/
│   ├── clean_input.wav              # First user question on the input timeline
│   ├── interrupt.wav                # Interruption utterance
│   ├── clean_output.wav             # Model response to the clean input
│   ├── clean_output.json            # Word-aligned clean response transcript
│   ├── clean_output_metadata.json   # Clean response speech segments
│   ├── dynamic_input.wav            # Input with the interruption inserted
│   ├── metadata.json                # Dynamic input text and segment timestamps
│   ├── dynamic_input.json           # Word-aligned dynamic input, used by count
│   ├── dynamic_output.wav           # Model response to the dynamic input
│   ├── dynamic_output.json          # Word-aligned dynamic response
│   └── dynamic_output_metadata.json # Dynamic response segments, used by step
├── 2/
└── dynamic_input_manifest.json      # Per-case interruption placement settings
```

The `clean_` prefix denotes an uninterrupted control run. The `dynamic_` prefix denotes a run in which the user interruption is inserted during the model response.

### `count`: word-aligned transcripts

The `count` task reads `dynamic_input.json` and `dynamic_output.json` by default. Both use this format:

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

### `step`: speech segments

The `step` task reads `metadata.json` and `dynamic_output_metadata.json` directly. Example input metadata:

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
python eval/evaluate.py Evaluation/my_model/anchor_count --task count
python eval/evaluate.py Evaluation/my_model/anchor_step --task step
```


### Optional arguments

| Argument | Purpose | Default |
| --- | --- | --- |
| `--workers` | Number of concurrent case requests | `4` |
| `--retries` | Additional attempts after request or response-parsing failures | `2` |

`root_dir` and `--task count|step` are required. Use `--help` to display the CLI.

### Evaluation outputs

Per-case results are saved in their original case directories, and the summary is saved in the dataset directory:

```text
Evaluation/my_model/anchor_count/
├── 1/
│   └── evaluation_result.json
├── 2/
│   └── evaluation_result.json
└── summary.json
```

`evaluation_result.json` contains `status` and anchor fields for `count`, or `tag` and `reason` for `step`; failed cases contain an `ERROR` status and error details.

`summary.json` contains category counts, completion status, the effective denominator, and anchoring accuracy (ACC).

Example summary using synthetic counts:

```json
{
  "total": 6,
  "category_counts": {
    "CORRECT": 2,
    "WRONG": 1,
    "NO_ANSWER": 1,
    "UNCLEAR": 1,
    "INVALID": 1
  },
  "complete": true,
  "correct": 2,
  "valid_cases": 5,
  "accuracy": 0.4
}
```
