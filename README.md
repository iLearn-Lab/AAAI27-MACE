# MACE (AAAI 2027)

**Multi-Perspective Answer-Candidate Evidence for Training-Free Fine-Grained Multimodal Question Answering**

Fumiao Wang, Haoyu Tang, Xuesong Liu, Han Jiang, and Qinghai Zheng

## Abstract

Multimodal large language models (MLLMs) often struggle with questions requiring fine-grained visual evidence. Relevant local details may be overlooked during global image reasoning. Existing training-free methods localize question- or prediction-relevant regions but retain only the top-1 answer from each augmented observation, discarding complementary candidate-level support below the top rank. To address this limitation, we propose MACE, a training-free Multi-Perspective Answer-Candidate Evidence framework for fine-grained multimodal question answering. MACE constructs a multi-perspective evidence pool consisting of context-guided, question-guided, and prediction-guided evidence. Candidate-Level Evidence Representation represents each evidence item using an answer-candidate distribution and its effective reliability, preserving predictive uncertainty and non-top-1 support. Structured Dirichlet Evidence Aggregation then controls within-group redundancy and integrates reliability- and credibility-weighted candidate support through fractional-count Dirichlet inference. Across five benchmarks and four MLLM backbones, MACE consistently improves accuracy over direct inference using the same frozen models and remains competitive with representative training-free baselines, validating the effectiveness of aggregating candidate-level support across complementary evidence perspectives.

![MACE overview: global and guided views provide answer-candidate distributions that are weighted and combined into a final prediction.](assets/mace-overview.png)

<!-- Add the public paper and supplementary-material links here once available. -->

## Setup

Use Python 3.12 and a CUDA-enabled Linux environment. The Qwen example uses two GPUs for answer generation and attention/gradient extraction.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download [TextVQA 0.5.1](https://textvqa.org/dataset/). Put the validation images directly in `data/textvqa/images/` and prepare the annotations:

```bash
python prepare_textvqa.py /path/to/TextVQA_0.5.1_val.json
```

## Run MACE on TextVQA

```bash
bash scripts/run.sh --model qwen2.5-vl-7b --dataset textvqa
```

Run `bash scripts/run.sh --list` to see supported model/dataset pairs (currently Qwen2.5-VL-7B/TextVQA only). For a 10-example check, use `bash scripts/run.sh --limit 10 --output outputs/smoke`. Set `CUDA_VISIBLE_DEVICES` to select two GPUs (default: `0,1`).

Predictions and posterior probabilities are written to `outputs/qwen_textvqa/predictions.json`; accuracy is in `scores.json`. The archived run scored **89.06%** on 5,000 validation examples (**89.1%** in Table 1), counting a prediction as correct if it matches at least one normalized reference answer.

## Paper results

| Backbone | TextVQA | DocVQA | POPE | MMMU | V* |
|---|---:|---:|---:|---:|---:|
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 89.1 | 85.8 | 88.3 | 51.2 | 67.0 |
| [LLaVA-1.5-7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) | 60.7 | 31.5 | 86.5 | 38.1 | 62.3 |

<details>
<summary>Full Table 1: baseline comparisons on five benchmarks (accuracy, %)</summary>

**Table 1.** Comparison with representative test-time visual intervention methods on five benchmarks (accuracy, %).

<table>
  <thead>
    <tr><th>Model</th><th>Method</th><th>Key Technique</th><th>TextVQA</th><th>DocVQA</th><th>POPE</th><th>MMMU</th><th>V<sup>*</sup></th></tr>
  </thead>
  <tbody>
    <tr><th rowspan="9"><a href="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct">Qwen</a></th><td>Base MLLM</td><td></td><td align="center">81.0</td><td align="center">77.3</td><td align="center">86.1</td><td align="center">47.3</td><td align="center">56.0</td></tr>
    <tr><td>FGVP-mask</td><td>Green mask overlay</td><td align="center">77.3</td><td align="center">56.6</td><td align="center">84.4</td><td align="center">46.0</td><td align="center">55.0</td></tr>
    <tr><td>FGVP-blur</td><td>Blur background</td><td align="center">72.3</td><td align="center">38.6</td><td align="center">81.3</td><td align="center">46.5</td><td align="center">40.8</td></tr>
    <tr><td>SoM</td><td>Grounded segments</td><td align="center">61.5</td><td align="center">57.4</td><td align="center">75.8</td><td align="center">45.1</td><td align="center">46.6</td></tr>
    <tr><td>API</td><td>Alpha channel fade</td><td align="center">81.6</td><td align="center">68.4</td><td align="center">85.8</td><td align="center">47.4</td><td align="center">50.8</td></tr>
    <tr><td>ViCrop</td><td>Add object crop</td><td align="center">83.8</td><td align="center">82.5</td><td align="center">86.7</td><td align="center">47.1</td><td align="center">61.8</td></tr>
    <tr><td>AttWarp</td><td>Rectilinear warping</td><td align="center">84.7</td><td align="center">84.1</td><td align="center">87.4</td><td align="center">50.4</td><td align="center">53.9</td></tr>
    <tr><td><strong>MACE (ours)</strong></td><td>Multi-evidence aggregation</td><td align="center"><strong>89.1</strong></td><td align="center"><strong>85.8</strong></td><td align="center"><strong>88.3</strong></td><td align="center"><strong>51.2</strong></td><td align="center"><strong>67.0</strong></td></tr>
    <tr><td><strong>Δ Accuracy</strong></td><td></td><td align="center">+8.1</td><td align="center">+8.5</td><td align="center">+2.2</td><td align="center">+3.9</td><td align="center">+11.0</td></tr>
  </tbody>
  <tbody>
    <tr><th rowspan="9"><a href="https://huggingface.co/llava-hf/llava-1.5-7b-hf">LLaVA</a></th><td>Base MLLM</td><td></td><td align="center">49.3</td><td align="center">18.1</td><td align="center">85.3</td><td align="center">36.9</td><td align="center">41.4</td></tr>
    <tr><td>FGVP-mask</td><td>Green mask overlay</td><td align="center">39.4</td><td align="center">19.0</td><td align="center">85.3</td><td align="center">36.1</td><td align="center">40.3</td></tr>
    <tr><td>FGVP-blur</td><td>Blur background</td><td align="center">33.9</td><td align="center">18.6</td><td align="center">83.1</td><td align="center">35.0</td><td align="center">35.6</td></tr>
    <tr><td>SoM</td><td>Grounded segments</td><td align="center">18.8</td><td align="center">15.8</td><td align="center">78.5</td><td align="center">35.6</td><td align="center">39.8</td></tr>
    <tr><td>API</td><td>Alpha channel fade</td><td align="center">49.9</td><td align="center">17.4</td><td align="center">85.9</td><td align="center">36.9</td><td align="center">42.4</td></tr>
    <tr><td>ViCrop</td><td>Add object crop</td><td align="center">56.3</td><td align="center">22.5</td><td align="center">87.0</td><td align="center">37.2</td><td align="center">57.6</td></tr>
    <tr><td>AttWarp</td><td>Rectilinear warping</td><td align="center">58.1</td><td align="center">25.5</td><td align="center"><strong>87.5</strong></td><td align="center"><strong>40.4</strong></td><td align="center">48.7</td></tr>
    <tr><td><strong>MACE (ours)</strong></td><td>Multi-evidence aggregation</td><td align="center"><strong>60.7</strong></td><td align="center"><strong>31.5</strong></td><td align="center">86.5</td><td align="center">38.1</td><td align="center"><strong>62.3</strong></td></tr>
    <tr><td><strong>Δ Accuracy</strong></td><td></td><td align="center">+11.4</td><td align="center">+13.4</td><td align="center">+1.2</td><td align="center">+1.2</td><td align="center">+20.9</td></tr>
  </tbody>
</table>

Δ is the percentage-point gain over the corresponding Base MLLM. Available V* baseline results are reproduced under the same evaluation settings.

</details>

**Datasets:** [TextVQA](https://textvqa.org/dataset/) · [DocVQA (Task 1)](https://rrc.cvc.uab.es/?ch=17&com=downloads) · [POPE](https://huggingface.co/datasets/lmms-lab/POPE) · [MMMU](https://mmmu-benchmark.github.io/) · [V*](https://huggingface.co/datasets/craigwu/vstar_bench)

**Models:** [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) · [LLaVA-1.5-7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) · [InstructBLIP-Vicuna-7B](https://huggingface.co/Salesforce/instructblip-vicuna-7b) · [InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B)

## Citation and acknowledgments

Please cite **MACE: Multi-Perspective Answer-Candidate Evidence for Training-Free Fine-Grained Multimodal Question Answering** (AAAI 2027).

Image preprocessing and adaptive cropping utilities are adapted from [ViCrop](https://github.com/saccharomycetes/mllms_know). We use [Hugging Face Transformers](https://github.com/huggingface/transformers) for model inference.
