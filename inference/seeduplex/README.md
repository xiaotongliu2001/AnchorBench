# Seeduplex Inference

This directory provides inference scripts for evaluating [Seeduplex](https://docs.volcengine.com/docs/doubao-voice/end-to-end-real-time-voice-full-duplex-version?lang=en) on AnchorBench.

Run all commands from the `Anchor_Bench/` project root.

## 1. Set up the environment

```bash
conda create -n doubao python=3.10
conda activate doubao
pip install -r inference/seeduplex/requirements.txt
```

## 2. Configure the API

Set `DOUBAO_API_KEY` in the project `.env`. Model and voice settings are configured in [`config.toml`](config.toml).

## 3. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/seeduplex/inference.py Evaluation/model_under_test/<task> --prefix clean_ --mode single-turn

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/seeduplex/inference.py Evaluation/model_under_test/<task> --prefix dynamic_ --mode interruption
```

`--mode` accepts `single-turn` or `interruption`. If omitted, it defaults to `single-turn` for `--prefix clean_` and `interruption` for other prefixes.
