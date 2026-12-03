"""Run the Qwen2.5-VL-7B / TextVQA main-table configuration."""
import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from candidates import generate_qwen_answer_with_confidence
from sdea import build_consistency, fuse, normalize_answer_text
from views import (
    ATT_LAYER, _build_qwen_local_prompt, _qwen_messages_from_images,
    attention_mass_in_bbox, bbox_from_att_image_adaptive, clamp_bbox,
    expand_bbox, gradient_attention_qwen2_5, propose_topk_bboxes_from_att_map,
    rel_attention_qwen2_5_multi_layers,
)


def collect_evidence(image, question, model, attention_model, processor):
    prompt = f"{question} Answer the question using a single word or phrase."
    local_prompt = _build_qwen_local_prompt(question, strict_mode=True)
    general_prompt = "Write a general description of the image. Answer the question using a single word or phrase."
    evidence = []

    def observe(source, prompt_text, bbox=None, att_map=None):
        images = [image] if bbox is None else [image, image.crop(tuple(bbox))]
        result = generate_qwen_answer_with_confidence(
            model, processor, _qwen_messages_from_images(images, prompt_text),
            max_new_tokens=20, candidate_topk=3, trace_topk=5, trace_steps=5,
            include_generation_trace=True, enable_clean_filter=bbox is not None,
        )
        box = clamp_bbox(bbox, image.size) if bbox is not None else None
        evidence.append({
            "source_type": source, "bbox": box, "answer": result["answer"],
            "normalized_answer": normalize_answer_text(result["normalized_answer"]),
            "text_confidence": result["text_confidence"],
            "visual_confidence": .5 if box is None else attention_mass_in_bbox(att_map, box, image.size),
            "answer_candidates": result["answer_candidates"], "generation_trace": result["generation_trace"],
        })

    observe("original", prompt)
    maps = rel_attention_qwen2_5_multi_layers(image, prompt, general_prompt, attention_model, processor, [ATT_LAYER])
    attention = next(iter(maps.values()))
    gradient = gradient_attention_qwen2_5(image, prompt, general_prompt, attention_model, processor)
    attention_model.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    def boxes(heatmap):
        return [c["bbox"] for c in propose_topk_bboxes_from_att_map(
            heatmap, image.size, bbox_size=224, top_k=1, iou_dedup_threshold=.6
        )]

    for box in boxes(attention):
        observe("same_layer_topk", local_prompt, box, attention)
        for scale in (1.2, 1.5):
            observe("multi_scale", local_prompt, expand_bbox(box, image.size, scale), attention)
    for box in boxes(gradient) or [bbox_from_att_image_adaptive(gradient, image.size, 224)]:
        observe("grad_att", prompt, box, gradient)
        observe("grad_att", prompt, expand_bbox(box, image.size, 1.2), gradient)

    _, scores = build_consistency([e["normalized_answer"] for e in evidence])
    for e, score in zip(evidence, scores):
        e["consistency_score"] = score
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/textvqa"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    records = json.loads((args.data / "data.json").read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]
    if torch.cuda.device_count() < 2:
        parser.error("This configuration uses two CUDA GPUs.")
    model_id = os.environ.get("MLLMS_KNOW_QWEN25_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, attn_implementation="sdpa", **kwargs)
    model.config.output_attentions = False
    model = model.eval().to("cuda:0")
    attention_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, attn_implementation="eager", **kwargs)
    attention_model.config.output_attentions = True
    attention_model = attention_model.eval().to("cuda:1")
    processor = AutoProcessor.from_pretrained(model_id, max_pixels=294912)
    if hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = 294912
    processor.image_processor.size["longest_edge"] = 294912

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for row in tqdm(records, desc="TextVQA"):
        with Image.open(args.data / "images" / row["image_path"]) as source:
            evidence = collect_evidence(source.convert("RGB"), row["question"], model, attention_model, processor)
        answer, posterior = fuse(evidence)
        results.append({**row, "original_answer": evidence[0]["answer"], "answer": answer, "posterior": posterior})
        if len(results) % 50 == 0:
            args.output.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    args.output.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
