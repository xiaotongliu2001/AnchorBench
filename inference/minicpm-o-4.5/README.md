# MiniCPM-o 4.5 Inference

This directory provides Hugging Face full-duplex inference scripts for evaluating [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) (`model.as_duplex()`) on AnchorBench.

Run all commands from the `Anchor_Bench/` project root.

## 1. Set up the environment

Create a Python 3.10 environment and install the inference dependencies:

```bash
conda create -n minicpm python=3.10 -y
conda activate minicpm
pip install -r inference/minicpm-o-4.5/requirements.txt
```

## 2. Configure model and voice settings (optional)

By default, the adapter loads `openbmb/MiniCPM-o-4_5`, uses its bundled `assets/audio_cases/hermione__system_ref_audio.wav` reference voice (passed to both the Thinker system prompt and Token2wav), and applies OpenBMB's official Audio-Duplex English Call system prompt:

> `Replicate the tone and style from the input audio. Your task is to be a helpful assistant using this voice pattern. Please answer the user's questions seriously and in a high quality. Please chat with the user in a high naturalness style. You are in duplex mode, where you can listen and speak at the same time.`

You can override paths using shell environment variables or CLI flags:

```bash
export MINICPM_MODEL_PATH="/path/to/MiniCPM-o-4_5"
export MINICPM_REF_AUDIO="/path/to/MiniCPM-o-4_5/assets/audio_cases/hermione__system_ref_audio.wav"
```

## 3. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/minicpm-o-4.5/inference.py Evaluation/minicpm/<task> --prefix clean_ --mode single-turn

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/minicpm-o-4.5/inference.py Evaluation/minicpm/<task> --prefix dynamic_ --mode interruption
```

### Multi-GPU sharding

To parallelize across multiple GPUs (for example 4 GPUs), pass `--shard-id` and `--num-shards`:

```bash
for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python inference/minicpm-o-4.5/inference.py \
        Evaluation/minicpm/<task> --prefix clean_ --mode single-turn \
        --shard-id $g --num-shards 4 &
done
wait
```

### Key options

| Option | Purpose | Default |
| --- | --- | --- |
| `--prefix` | Input/output WAV filename prefix (`clean_` or `dynamic_`) | `dynamic_` (or inferred from `--mode`) |
| `--mode` | `single-turn` or `interruption` | Inferred from `--prefix` |
| `--task` | `counting` or `walkthrough` | Inferred from `root_dir` name |
| `--model-path` | Local model directory or HF repo ID | `openbmb/MiniCPM-o-4_5` |
| `--ref-audio` | Reference WAV path | `<model>/assets/audio_cases/hermione__system_ref_audio.wav` |
| `--system-prompt` | Override system prompt text | Official Audio-Duplex English preset |
| `--no-sys-ref-audio` | Pass `ref_audio` only to Token2wav (omit from Thinker) | Disabled (`--pass-sys-ref-audio` is default) |
| `--overwrite` | Regenerate outputs even when verified outputs exist | Disabled |
| `--validate-only` | Validate inputs and metadata without loading GPU weights | Disabled |
