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

| Model | Method | Key technique | TextVQA | DocVQA | POPE | MMMU | V* |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen | Base MLLM | — | 81.0 | 77.3 | 86.1 | 47.3 | 56.0 |
| Qwen | FGVP-mask | Green mask overlay | 77.3 | 56.6 | 84.4 | 46.0 | 55.0 |
| Qwen | FGVP-blur | Blur background | 72.3 | 38.6 | 81.3 | 46.5 | 40.8 |
| Qwen | SoM | Grounded segments | 61.5 | 57.4 | 75.8 | 45.1 | 46.6 |
| Qwen | API | Alpha channel fade | 81.6 | 68.4 | 85.8 | 47.4 | 50.8 |
| Qwen | ViCrop | Add object crop | 83.8 | 82.5 | 86.7 | 47.1 | 61.8 |
| Qwen | AttWarp | Rectilinear warping | 84.7 | 84.1 | 87.4 | 50.4 | 53.9 |
| Qwen | **MACE (ours)** | Multi-evidence aggregation | **89.1** | **85.8** | **88.3** | **51.2** | **67.0** |
| Qwen | Δ Accuracy | — | +8.1 | +8.5 | +2.2 | +3.9 | +11.0 |
| LLaVA | Base MLLM | — | 49.3 | 18.1 | 85.3 | 36.9 | 41.4 |
| LLaVA | FGVP-mask | Green mask overlay | 39.4 | 19.0 | 85.3 | 36.1 | 40.3 |
| LLaVA | FGVP-blur | Blur background | 33.9 | 18.6 | 83.1 | 35.0 | 35.6 |
| LLaVA | SoM | Grounded segments | 18.8 | 15.8 | 78.5 | 35.6 | 39.8 |
| LLaVA | API | Alpha channel fade | 49.9 | 17.4 | 85.9 | 36.9 | 42.4 |
| LLaVA | ViCrop | Add object crop | 56.3 | 22.5 | 87.0 | 37.2 | 57.6 |
| LLaVA | AttWarp | Rectilinear warping | 58.1 | 25.5 | **87.5** | **40.4** | 48.7 |
| LLaVA | **MACE (ours)** | Multi-evidence aggregation | **60.7** | **31.5** | 86.5 | 38.1 | **62.3** |
| LLaVA | Δ Accuracy | — | +11.4 | +13.4 | +1.2 | +1.2 | +20.9 |

Δ is the gain over the corresponding base model in percentage points. Baseline values follow the paper: we use AttWarp’s reported results for overlapping settings and reproduce available V* baselines under the same evaluation settings.

</details>

## Citation and acknowledgments

Please cite **MACE: Multi-Perspective Answer-Candidate Evidence for Training-Free Fine-Grained Multimodal Question Answering** (AAAI 2027).

Image preprocessing and adaptive cropping utilities are adapted from [ViCrop](https://github.com/saccharomycetes/mllms_know). We use [Hugging Face Transformers](https://github.com/huggingface/transformers) to load Qwen2.5-VL and generate answer candidates.
