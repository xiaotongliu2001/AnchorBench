# GPT Realtime Inference

This directory provides inference scripts for evaluating [GPT Realtime](https://developers.openai.com/api/docs/guides/realtime) on AnchorBench.

Run all commands from the `Anchor_Bench/` project root.

## 1. Set up the environment

```bash
conda create -n gpt-realtime -c conda-forge python=3.10 nodejs=18 pip
conda activate gpt-realtime
python -m pip install python-dotenv
npm --prefix inference/gpt ci
```

## 2. Configure the API

Set `OPENAI_API_KEY` in the project `.env`.

## 3. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/gpt/inference.py Evaluation/model_under_test/<task> --prefix clean_ --workers 4 --model gpt-realtime-2.1

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/gpt/inference.py Evaluation/model_under_test/<task> --prefix dynamic_ --workers 4 --model gpt-realtime-2.1
```

`--workers` sets the number of concurrent cases (default: `4`). `--model` defaults to `gpt-realtime-2.1`.
