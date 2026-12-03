# PersonaPlex Inference

This directory provides inference scripts for evaluating [PersonaPlex](https://github.com/NVIDIA/personaplex) on AnchorBench.

Run all commands from the `Anchor_Bench/` project root.

## 1. Setup

Follow the official [installation](https://github.com/NVIDIA/personaplex#installation) and [offline evaluation](https://github.com/NVIDIA/personaplex#offline-evaluation) instructions to prepare the environment and Hugging Face access.

## 2. Prompt

We use `NATF2.pt` as the voice prompt and the following text prompt for both Counting and Walkthrough:

```text
You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.
```

## 3. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`. By default, the official engine downloads model assets from Hugging Face or reuses its cache.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/personaplex/inference.py Evaluation/model_under_test/<task> --prefix clean_

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/personaplex/inference.py Evaluation/model_under_test/<task> --prefix dynamic_
```

To load local weights, tokenizer, and voices instead, add `--model-dir /path/to/model_weights`.
