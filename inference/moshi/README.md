# Moshi Inference

This directory provides inference scripts for evaluating [Moshi](https://github.com/kyutai-labs/moshi) on AnchorBench.

Run all commands from the `Anchor_Bench/` project root.

## 1. Set up the environment

Follow the [official installation instructions](https://github.com/kyutai-labs/moshi#requirements) and use the same environment for the server and this client. Install the additional client dependencies:

```bash
pip install soundfile websockets
pip install "torchaudio==$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
```

Use a `torchaudio` build matching the installed `torch` version and CUDA/CPU build.

Launch the Moshi server using the official script:

```bash
python -m moshi.server
```

## 2. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`. The default server address is `127.0.0.1:8998`; use `--server-url <host>:<port>` for another server.

```bash
# Clean inference
python inference/moshi/inference.py Evaluation/model_under_test/<task> --prefix clean_

# Inference with interruption
python inference/moshi/inference.py Evaluation/model_under_test/<task> --prefix dynamic_
```
