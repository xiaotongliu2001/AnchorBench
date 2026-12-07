# Freeze-Omni Inference

This directory provides inference scripts for evaluating [Freeze-Omni](https://github.com/VITA-MLLM/Freeze-Omni) on AnchorBench.

Run all client commands from the `Anchor_Bench/` project root.

## 1. Set up the environment

Use the environment installed following the [official Freeze-Omni setup](https://github.com/VITA-MLLM/Freeze-Omni#requirements-and-installation). Activate it and install the additional client dependencies:

```bash
conda activate freeze-omni
pip install "python-socketio[client]>=5,<6" urllib3
```

## 2. Start the model server

Download the Freeze-Omni and Qwen2-7B-Instruct checkpoints following the official instructions.

In the official repository, configure the IP, port, and checkpoint paths in [`scripts/run_demo_server.sh`](https://github.com/VITA-MLLM/Freeze-Omni/blob/main/scripts/run_demo_server.sh), then start the server:

```bash
bash scripts/run_demo_server.sh
```

## 3. Run inference

Replace `<task>` with `anchor_counting` or `anchor_walkthrough`. The examples use the default local server address, `127.0.0.1:8081`; change it if your server uses a different address or port.

```bash
# Clean inference: clean_input.wav → clean_output.wav
python inference/freeze-omni/inference.py Evaluation/model_under_test/<task> --prefix clean_ --server-url 127.0.0.1:8081

# Inference with interruption: dynamic_input.wav → dynamic_output.wav
python inference/freeze-omni/inference.py Evaluation/model_under_test/<task> --prefix dynamic_ --server-url 127.0.0.1:8081
```

## 4. Options

| Argument | Description | Default |
| --- | --- | --- |
| `root_dir` | Task directory containing numbered sample directories | Required |
| `--server-url` | Server address as `host:port`, for example `127.0.0.1:8081`; the client connects over HTTPS | Required |
| `--prefix` | Input and output filename prefix, typically `clean_` or `dynamic_` | `dynamic_` |
| `--max-extra-seconds` | Maximum additional streaming time after the input ends, in seconds | `600` |
| `--overwrite` | Regenerate outputs, including samples with completion markers | Disabled |
| `--validate-only` | Check sample discovery and input file existence, then exit | Disabled |
| `--fail-fast` | Exit when a sample fails after applicable session retries | Disabled |
