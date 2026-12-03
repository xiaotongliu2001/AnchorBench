# Gemini Inference

This directory provides inference scripts for evaluating [Gemini Live](https://ai.google.dev/gemini-api/docs/live) on AnchorBench.

Run all commands from the `Anchor_Bench/` project root.

## 1. Set up the environment

```bash
conda create -n gemini python=3.10
conda activate gemini
pip install -r inference/gemini/requirements.txt
```

## 2. Configure the API

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in the project `.env`. The default model is `gemini-3.1-flash-live-preview`.

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.1-flash-live-preview
```

## 3. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/gemini/inference.py Evaluation/model_under_test/<task> --prefix clean_ --mode single-turn

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/gemini/inference.py Evaluation/model_under_test/<task> --prefix dynamic_ --mode interruption
```

`--mode` accepts `single-turn` or `interruption`. If omitted, it defaults to `single-turn` for `--prefix clean_` and `interruption` for other prefixes.

