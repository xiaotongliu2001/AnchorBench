# AnchorBench: A Benchmark for Evaluating Speech Progress Awareness in Full-Duplex Models


<p align="center">
  <img src="docs/logo.jpg" alt="AnchorBench logo" width="70%">
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2609.05592-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2609.05592)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-yellow)](https://huggingface.co/datasets/Colachicken/AnchorBench)

</div>

## Abstract
We introduce AnchorBench, a benchmark for evaluating the ability of full-duplex models to identify their own progress in spoken responses. AnchorBench comprises two tasks: Counting, which requires the model to count sequentially, and Walkthrough, which requires the model to provide step-by-step explanations or instructions, making it more representative of real-world scenarios. Each task contains 100 examples. We release the datasets and evaluation code to support reproducible evaluation and further research on reliable speech resumption in full-duplex dialogue.

## What is Anchoring

In the context of full-duplex modeling, Anchoring is an interruption during an ongoing task that tests whether a model can retain and report the task's current state—for example, the number it has reached while counting or the step it has completed in a procedure.

![Overview of the Counting and Walkthrough tasks](docs/overview.png)

## Evaluation Results

![AnchorBench evaluation results](docs/table.png)

<table>
<tr>
<td valign="top">
<h3>Counting (100 Cases)</h3>
<table>
<thead>
<tr><th>Model</th><th>ACC ↑</th><th>Stop Latency (s) ↓</th><th>Response Latency (s) ↓</th></tr>
</thead>
<tbody>
<tr><td>GPT-Realtime-2.1</td><td align="center"><strong>56.18%</strong></td><td align="center"><strong>0.273</strong></td><td align="center">1.721</td></tr>
<tr><td>Gemini 3.1 Flash Live</td><td align="center">38.89%</td><td align="center">0.457</td><td align="center">1.370</td></tr>
<tr><td>Seeduplex</td><td align="center">15.94%</td><td align="center">0.548</td><td align="center">1.668</td></tr>
<tr><td>Freeze-Omni</td><td align="center">23.08%</td><td align="center">1.149</td><td align="center">1.189</td></tr>
<tr><td>MiniCPM-o 4.5</td><td align="center">42.22%</td><td align="center">1.990</td><td align="center">2.401</td></tr>
<tr><td>Moshi</td><td align="center">8.33%</td><td align="center">0.945</td><td align="center">4.704</td></tr>
<tr><td>PersonaPlex</td><td align="center">31.58%</td><td align="center">0.631</td><td align="center"><strong>0.343</strong></td></tr>
</tbody>
</table>
</td>
<td valign="top">
<h3>Walkthrough (100 Cases)</h3>
<table>
<thead>
<tr><th>Model</th><th>ACC ↑</th><th>Stop Latency (s) ↓</th><th>Response Latency (s) ↓</th></tr>
</thead>
<tbody>
<tr><td>GPT-Realtime-2.1</td><td align="center"><strong>81.00%</strong></td><td align="center"><strong>0.403</strong></td><td align="center">1.769</td></tr>
<tr><td>Gemini 3.1 Flash Live</td><td align="center">43.75%</td><td align="center">0.730</td><td align="center">1.277</td></tr>
<tr><td>Seeduplex</td><td align="center">2.08%</td><td align="center">0.864</td><td align="center">1.681</td></tr>
<tr><td>Freeze-Omni</td><td align="center">10.00%</td><td align="center">2.731</td><td align="center">1.860</td></tr>
<tr><td>MiniCPM-o 4.5</td><td align="center">41.67%</td><td align="center">2.457</td><td align="center">2.421</td></tr>
<tr><td>Moshi</td><td align="center">10.26%</td><td align="center">1.057</td><td align="center">8.714</td></tr>
<tr><td>PersonaPlex</td><td align="center">28.40%</td><td align="center">2.078</td><td align="center"><strong>0.350</strong></td></tr>
</tbody>
</table>
</td>
</tr>
</table>

### Metrics

- **Correct:** Number of responses that correctly identify the anchor requested by the interruption.
- **Valid:** Cases are invalid if the response to the interruption is missing, unintelligible, internally inconsistent, or otherwise unjudgeable.
- **Accuracy (ACC):** Percentage of valid cases with correct responses, calculated as Correct / Valid × 100%.

We adopt the stop latency and response latency metrics from [Full-Duplex-Bench v1.5](https://arxiv.org/abs/2507.23159).

- **Stop latency:** Mean duration of user–model speech overlaps.
- **Response latency:** Mean time from the end of a user speech segment to the start of the model’s next utterance.

> **Evaluation note.** For this release, we expanded the evaluation dataset and refined the criteria for judging model responses. As a result, the scores reported here may differ from those in the [paper](https://arxiv.org/abs/2609.05592).

## Getting Started

Run all commands below from the **`Anchor_Bench/` project root**.

### 1. Install dependencies

Create and activate the `anchorbench` Conda environment with Python 3.10, then install the dependencies, including PyTorch and torchaudio with CUDA 12.8:

```bash
conda create -n anchorbench python=3.10
conda activate anchorbench
pip install -r eval/requirements-audio.txt
```

### 2. Configure the judge

Create a `.env` file in the `Anchor_Bench/` project root and configure the judge as follows; see [`.env.example`](.env.example):

```dotenv
JUDGE_API_KEY=your_openai_api_key
JUDGE_BASE_URL=https://api.openai.com/v1
JUDGE_MODEL=gpt-6.2-sol
JUDGE_MAX_TOKENS=5096
JUDGE_TIMEOUT=120
```

### 3. Download datasets

Download the Counting and Walkthrough datasets from
[AnchorBench on Hugging Face](https://huggingface.co/datasets/Colachicken/AnchorBench/tree/main).
Run the following commands from the `Anchor_Bench/` project root:

```bash
pip install -U huggingface_hub
hf download Colachicken/AnchorBench --repo-type dataset --local-dir datasets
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

### 4. Prepare working directories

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

### 5. Inference and Evaluation

For each task, run the model under evaluation to generate the clean response, construct the dynamic input, and run the model again with the interruption. See [inference scripts](inference/) for model-specific instructions:

```text
clean_input.wav → model inference → clean_output.wav
  → ASR + VAD → clean_output_metadata.json
  → insert interrupt.wav → dynamic_input.wav + updated metadata.json
  → model inference → dynamic_output.wav
  → ASR (+ VAD segmentation) → anchoring evaluation and latency calculation
```

Detailed data preparation and evaluation instructions are available in [`eval/`](eval/README.md). Integrated shell scripts are also provided below to run the workflow.

1. Run inference on `clean_input.wav` to generate `clean_output.wav` for every sample.

2. Run `prepare_dynamic_input.sh` to transcribe and segment the clean response, then generate `dynamic_input.wav`:

   ```bash
   # Counting
   bash eval/prepare_dynamic_input.sh Evaluation/model_under_test/anchor_counting counting

   # Walkthrough
   bash eval/prepare_dynamic_input.sh Evaluation/model_under_test/anchor_walkthrough walkthrough
   ```

3. Run inference on `dynamic_input.wav` to generate `dynamic_output.wav` for every sample.

4. Run `run_evaluation.sh` to transcribe and segment the dynamic response as required by the task, then perform anchoring evaluation and latency measurement:

   ```bash
   # Counting
   bash eval/run_evaluation.sh Evaluation/model_under_test/anchor_counting counting

   # Walkthrough
   bash eval/run_evaluation.sh Evaluation/model_under_test/anchor_walkthrough walkthrough
   ```

## Benchmark Contributors

Xiaotong Liu, Xuanning Zhou

## Citation

If you find AnchorBench helpful for your research, please consider citing our [paper](https://arxiv.org/abs/2609.05592):

```bibtex
@article{zhou2026selflistening,
  title={What Did I Just Say? Self-Listening for Full-Duplex Speech Models},
  author={Zhou, Xuanning and Ao, Junyi and Liu, Xiaotong and Ko, Tom and Wang, Benyou and Li, Haizhou},
  journal={arXiv preprint arXiv:2609.05592},
  year={2026}
}
```
