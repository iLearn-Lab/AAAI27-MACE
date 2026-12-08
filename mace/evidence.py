"""Candidate decoding and evidence utilities."""

import difflib
import math
import re
import numpy as np
import torch
from .vision_utils import (
    prepare_qwen2_5_input,
)




QWEN_IMAGE_TOKEN_ID = 151655


def normalize_answer_text(text):
    """
    Normalize free-form generated text for evidence-level matching.
    """

    if text is None:
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\s\.\,\!\?\:\;\"\'\(\)\[\]\{\}_\-]+", "", text)
    text = re.sub(r"[\s\.\,\!\?\:\;\"\'\(\)\[\]\{\}_\-]+$", "", text)
    return text.strip()


def clean_generated_answer_text(text):
    """
    Light cleanup for generated short answers without changing semantics.
    """

    if text is None:
        return ""
    text = str(text).replace("\r", " ").replace("\n", " ")
    text = text.replace(" & ", " and ")
    text = text.replace("&", " and ")
    text = text.replace("_", " ")
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def answer_shape_penalty(text):
    """
    Conservative form-only penalty used for candidate reranking.
    """

    if text is None:
        return 0.0
    raw = str(text).strip()
    lowered = raw.lower()
    penalty = 0.0

    if len(raw) > 32:
        penalty += 0.08
    if re.search(r"(.)\1{2,}$", lowered):
        penalty += 0.18
    elif re.search(r"([a-z0-9])\1$", lowered) and len(lowered) >= 5:
        penalty += 0.06
    if re.search(r"[a-z]{3,}\d+[a-z]{3,}", lowered):
        penalty += 0.08
    if re.search(r"[^\w\s\-\:\.'/&]", raw):
        penalty += 0.04
    return float(penalty)


def is_noisy_generated_answer(text):
    """
    Detect obviously corrupted local OCR-style outputs conservatively.
    """

    if text is None:
        return False
    raw = str(text)
    lowered = raw.lower()
    suspicious_patterns = [
        "addcriterion",
        "{\"idx\"",
        "\"idx\"",
        "\"txt\"",
        "```",
    ]
    if any(pat in lowered for pat in suspicious_patterns):
        return True
    if "{" in raw or "}" in raw:
        return True
    if len(raw.strip()) > 48:
        return True
    if raw.count("\n") >= 2:
        return True
    return False


def filter_answer_candidates(
    answer_candidates,
    fallback_answer,
    enable_clean_filter=False,
    enable_quality_rerank=False,
):
    """
    Optionally remove obviously corrupted candidates and renormalize probs.
    """

    if not answer_candidates:
        cleaned = clean_generated_answer_text(fallback_answer)
        return [], cleaned, normalize_answer_text(cleaned)

    normalized_candidates = []
    for candidate in answer_candidates:
        candidate_copy = dict(candidate)
        cleaned_answer = clean_generated_answer_text(candidate_copy.get("answer", ""))
        candidate_copy["answer"] = cleaned_answer
        candidate_copy["normalized_answer"] = normalize_answer_text(cleaned_answer)
        candidate_copy["_noisy"] = bool(enable_clean_filter and is_noisy_generated_answer(candidate.get("answer", "")))
        normalized_candidates.append(candidate_copy)

    kept_candidates = [candidate for candidate in normalized_candidates if not candidate["_noisy"]]
    if not kept_candidates:
        kept_candidates = normalized_candidates

    prob_sum = sum(max(float(candidate.get("candidate_prob", 0.0)), 0.0) for candidate in kept_candidates)
    if prob_sum > 1e-12:
        for candidate in kept_candidates:
            candidate["candidate_prob"] = float(
                max(float(candidate.get("candidate_prob", 0.0)), 0.0) / prob_sum
            )

    cleaned_candidates = []
    for rank, candidate in enumerate(sorted(
        kept_candidates,
        key=lambda x: (float(x.get("candidate_prob", 0.0)), float(x.get("sequence_score", 0.0))),
        reverse=True,
    )):
        candidate.pop("_noisy", None)
        candidate["rank"] = int(rank)
        cleaned_candidates.append(candidate)

    if enable_quality_rerank:
        for candidate in cleaned_candidates:
            prob = max(float(candidate.get("candidate_prob", 0.0)), 0.0)
            penalty = answer_shape_penalty(candidate.get("answer", ""))
            candidate["_rerank_score"] = float(prob - penalty)
        cleaned_candidates.sort(
            key=lambda x: (
                float(x.get("_rerank_score", 0.0)),
                float(x.get("candidate_prob", 0.0)),
                float(x.get("sequence_score", 0.0)),
            ),
            reverse=True,
        )
        for rank, candidate in enumerate(cleaned_candidates):
            candidate.pop("_rerank_score", None)
            candidate["rank"] = int(rank)

    best_candidate = cleaned_candidates[0]
    final_answer = best_candidate.get("answer", "")
    final_normalized = best_candidate.get("normalized_answer", "")
    return cleaned_candidates, final_answer, final_normalized


def clamp_bbox(bbox, image_size):
    """
    Clamp bbox inside image bounds and guarantee non-empty area.
    """

    width, height = image_size
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(width - 1, round(x1))))
    y1 = int(max(0, min(height - 1, round(y1))))
    x2 = int(max(1, min(width, round(x2))))
    y2 = int(max(1, min(height, round(y2))))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return [x1, y1, x2, y2]


def bbox_iou(box_a, box_b):
    """
    Compute IoU of two xyxy boxes.
    """

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-8))


def expand_bbox(bbox, image_size, expansion_ratio):
    """
    Expand bbox around center and clamp it inside the image.
    """

    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * expansion_ratio
    h = (y2 - y1) * expansion_ratio
    new_bbox = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    return clamp_bbox(new_bbox, image_size)


def _window_to_bbox(max_att_pos, block_num, block_size, selected_bbox_size, image_size):
    """
    Convert attention window location to image-space bbox.
    """

    x_center = int(max_att_pos[0] * block_size[0] + block_size[0] * block_num[0] / 2)
    y_center = int(max_att_pos[1] * block_size[1] + block_size[1] * block_num[1] / 2)

    x_center = selected_bbox_size // 2 if x_center < selected_bbox_size // 2 else x_center
    y_center = selected_bbox_size // 2 if y_center < selected_bbox_size // 2 else y_center
    x_center = image_size[0] - selected_bbox_size // 2 if x_center > image_size[0] - selected_bbox_size // 2 else x_center
    y_center = image_size[1] - selected_bbox_size // 2 if y_center > image_size[1] - selected_bbox_size // 2 else y_center

    x1 = max(0, x_center - selected_bbox_size // 2)
    y1 = max(0, y_center - selected_bbox_size // 2)
    x2 = min(image_size[0], x_center + selected_bbox_size // 2)
    y2 = min(image_size[1], y_center + selected_bbox_size // 2)
    return clamp_bbox([x1, y1, x2, y2], image_size)


def propose_topk_bboxes_from_att_map(
    att_map,
    image_size,
    bbox_size=224,
    top_k=3,
    iou_dedup_threshold=0.6,
    ratios=None,
):
    """
    Propose top-k candidate bboxes from one attention map with IoU dedup.
    """

    if ratios is None:
        ratios = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

    att_h, att_w = att_map.shape
    block_size = (image_size[0] / att_w, image_size[1] / att_h)
    candidates = []

    for ratio in ratios:
        block_num = (
            min(int(bbox_size * ratio / block_size[0]), att_w),
            min(int(bbox_size * ratio / block_size[1]), att_h),
        )
        if block_num[0] <= 0 or block_num[1] <= 0:
            continue
        if att_w - block_num[0] < 0 or att_h - block_num[1] < 0:
            continue

        for x in range(att_w - block_num[0] + 1):
            for y in range(att_h - block_num[1] + 1):
                att_sum = float(att_map[y : y + block_num[1], x : x + block_num[0]].sum())
                area = float(block_num[0] * block_num[1])
                score = att_sum / max(math.sqrt(area), 1.0)
                selected_bbox_size = bbox_size * ratio
                bbox = _window_to_bbox(
                    max_att_pos=(x, y),
                    block_num=block_num,
                    block_size=block_size,
                    selected_bbox_size=selected_bbox_size,
                    image_size=image_size,
                )
                candidates.append(
                    {
                        "bbox": bbox,
                        "score": score,
                        "raw_score": att_sum,
                        "ratio": ratio,
                    }
                )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected = []
    for cand in candidates:
        if len(selected) >= top_k:
            break
        if all(bbox_iou(cand["bbox"], s["bbox"]) < iou_dedup_threshold for s in selected):
            selected.append(cand)
    return selected


def _cell_center_to_bbox(cell_x, cell_y, att_shape, image_size, bbox_size):
    """
    Convert one attention-grid cell center into a fixed-size image bbox.
    """

    att_h, att_w = att_shape
    block_w = image_size[0] / max(att_w, 1)
    block_h = image_size[1] / max(att_h, 1)
    cx = (cell_x + 0.5) * block_w
    cy = (cell_y + 0.5) * block_h
    half = bbox_size / 2.0
    return clamp_bbox([cx - half, cy - half, cx + half, cy + half], image_size)


def _centered_square_bbox(cx, cy, side_length, image_size):
    """
    Build one square bbox centered at (cx, cy).
    """

    half = side_length / 2.0
    return clamp_bbox([cx - half, cy - half, cx + half, cy + half], image_size)


def propose_peak_bboxes_from_map(
    att_map,
    image_size,
    bbox_size=224,
    top_k=3,
    iou_dedup_threshold=0.6,
    peak_window=3,
    peak_rel_threshold=0.2,
):
    """
    Propose peak-centered bboxes from one map using local maxima instead of sliding windows.
    """

    score_map = np.maximum(np.asarray(att_map, dtype=np.float32), 0.0)
    if score_map.size == 0 or float(score_map.max()) <= 0.0:
        return []

    max_value = float(score_map.max())
    att_h, att_w = score_map.shape
    radius = max(1, int(peak_window) // 2)
    candidates = []

    for y in range(att_h):
        for x in range(att_w):
            value = float(score_map[y, x])
            if value <= 0.0 or value < max_value * float(peak_rel_threshold):
                continue
            y1 = max(0, y - radius)
            y2 = min(att_h, y + radius + 1)
            x1 = max(0, x - radius)
            x2 = min(att_w, x + radius + 1)
            neighborhood = score_map[y1:y2, x1:x2]
            if value < float(neighborhood.max()):
                continue

            bbox = _cell_center_to_bbox(
                cell_x=x,
                cell_y=y,
                att_shape=(att_h, att_w),
                image_size=image_size,
                bbox_size=bbox_size,
            )
            candidates.append(
                {
                    "bbox": bbox,
                    "score": value,
                    "raw_score": value,
                    "peak_xy": [int(x), int(y)],
                }
            )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected = []
    for cand in candidates:
        if len(selected) >= top_k:
            break
        if all(bbox_iou(cand["bbox"], s["bbox"]) < iou_dedup_threshold for s in selected):
            selected.append(cand)
    return selected


def _extract_connected_components(binary_mask):
    """
    Extract 4-connected components from a boolean mask.
    """

    h, w = binary_mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components = []

    for y in range(h):
        for x in range(w):
            if not binary_mask[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            component = []

            while stack:
                cy, cx = stack.pop()
                component.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if ny < 0 or ny >= h or nx < 0 or nx >= w:
                        continue
                    if visited[ny, nx] or not binary_mask[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))

            components.append(component)

    return components


def propose_component_bboxes_from_map(
    att_map,
    image_size,
    bbox_size=224,
    top_k=3,
    iou_dedup_threshold=0.6,
    threshold_percentile=85.0,
):
    """
    Propose component-centered bboxes from one map using thresholded connected components.
    """

    score_map = np.maximum(np.asarray(att_map, dtype=np.float32), 0.0)
    if score_map.size == 0 or float(score_map.max()) <= 0.0:
        return []

    positive = score_map[score_map > 0]
    if positive.size == 0:
        return []

    normalized = score_map / max(float(score_map.max()), 1e-8)
    threshold = float(np.percentile(positive / max(float(score_map.max()), 1e-8), threshold_percentile))
    binary_mask = normalized >= threshold
    components = _extract_connected_components(binary_mask)

    att_h, att_w = score_map.shape
    block_w = image_size[0] / max(att_w, 1)
    block_h = image_size[1] / max(att_h, 1)
    candidates = []

    for component in components:
        if not component:
            continue

        ys = np.array([p[0] for p in component], dtype=np.float32)
        xs = np.array([p[1] for p in component], dtype=np.float32)
        weights = np.array([score_map[int(y), int(x)] for y, x in component], dtype=np.float32)
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            continue

        cx = float(((xs + 0.5) * weights).sum() / weight_sum) * block_w
        cy = float(((ys + 0.5) * weights).sum() / weight_sum) * block_h

        span_w = float((xs.max() - xs.min() + 1.0) * block_w)
        span_h = float((ys.max() - ys.min() + 1.0) * block_h)
        side_length = max(float(bbox_size), span_w, span_h)
        bbox = _centered_square_bbox(cx, cy, side_length, image_size)

        area = max(1.0, float(len(component)))
        score = float(weight_sum / math.sqrt(area))
        candidates.append(
            {
                "bbox": bbox,
                "score": score,
                "raw_score": float(weight_sum),
                "component_size": int(len(component)),
            }
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected = []
    for cand in candidates:
        if len(selected) >= top_k:
            break
        if all(bbox_iou(cand["bbox"], s["bbox"]) < iou_dedup_threshold for s in selected):
            selected.append(cand)
    return selected


def attention_mass_in_bbox(att_map, bbox, image_size):
    """
    Compute normalized positive attention mass inside bbox as visual confidence proxy.
    """

    mass_map = np.maximum(att_map, 0.0)
    total = float(mass_map.sum())
    if total <= 0:
        return 0.0

    x1, y1, x2, y2 = bbox
    width, height = image_size
    att_h, att_w = mass_map.shape

    ax1 = int(np.floor(x1 / max(width, 1) * att_w))
    ay1 = int(np.floor(y1 / max(height, 1) * att_h))
    ax2 = int(np.ceil(x2 / max(width, 1) * att_w))
    ay2 = int(np.ceil(y2 / max(height, 1) * att_h))

    ax1 = max(0, min(att_w - 1, ax1))
    ay1 = max(0, min(att_h - 1, ay1))
    ax2 = max(ax1 + 1, min(att_w, ax2))
    ay2 = max(ay1 + 1, min(att_h, ay2))

    inside = float(mass_map[ay1:ay2, ax1:ax2].sum())
    return float(np.clip(inside / total, 0.0, 1.0))


def _decode_generated_text(processor, input_ids, generated):
    """
    Decode generated continuation only.
    """

    gen_ids = generated[:, input_ids.shape[1] :]
    text = processor.batch_decode(
        gen_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return text, gen_ids


def _calc_avg_token_logprob(scores, gen_ids):
    """
    Compute average token log-prob from generation step scores.
    """

    if scores is None or len(scores) == 0 or gen_ids.shape[1] == 0:
        return None

    logprobs = []
    steps = min(len(scores), gen_ids.shape[1])
    for step in range(steps):
        token_id = int(gen_ids[0, step].item())
        step_logprob = torch.log_softmax(scores[step][0].to(torch.float32), dim=-1)[token_id].item()
        logprobs.append(step_logprob)

    if not logprobs:
        return None
    return float(np.mean(logprobs))


def _calc_token_logprobs(scores, gen_ids):
    """
    Compute per-token log-probs for one generated continuation.
    """

    if scores is None or len(scores) == 0 or gen_ids.shape[1] == 0:
        return []

    logprobs = []
    steps = min(len(scores), gen_ids.shape[1])
    for step in range(steps):
        token_id = int(gen_ids[0, step].item())
        step_logprob = torch.log_softmax(scores[step][0].to(torch.float32), dim=-1)[token_id].item()
        logprobs.append(float(step_logprob))
    return logprobs


def _extract_step_top_tokens(scores, tokenizer, top_k=5, max_steps=5):
    """
    Extract top-k token alternatives for the first few generation steps.
    """

    if scores is None or len(scores) == 0 or top_k <= 0 or max_steps <= 0:
        return []

    step_candidates = []
    num_steps = min(len(scores), max_steps)
    for step in range(num_steps):
        logits = scores[step][0].to(torch.float32)
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        values, indices = torch.topk(log_probs, k=min(top_k, log_probs.shape[-1]))

        top_items = []
        for token_logprob, token_id in zip(values.tolist(), indices.tolist()):
            token_str = tokenizer.convert_ids_to_tokens(int(token_id))
            top_items.append(
                {
                    "token_id": int(token_id),
                    "token": token_str,
                    "logprob": float(token_logprob),
                    "prob": float(probs[int(token_id)].item()),
                }
            )

        step_candidates.append(
            {
                "step": int(step),
                "top_tokens": top_items,
            }
        )
    return step_candidates


def _decode_single_continuation(processor, input_ids, sequence_ids):
    """
    Decode one generated sequence continuation only.
    """

    gen_ids = sequence_ids[:, input_ids.shape[1] :]
    text = processor.batch_decode(
        gen_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return text, gen_ids


def _build_answer_candidates(model, processor, inputs, max_new_tokens, candidate_topk):
    """
    Build sequence-level top-k answer candidates with beam search when requested.
    """

    if candidate_topk <= 1:
        return []

    try:
        generation = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=candidate_topk,
            num_return_sequences=candidate_topk,
            return_dict_in_generate=True,
            output_scores=True,
        )
    except TypeError:
        return []

    sequence_scores = getattr(generation, "sequences_scores", None)
    if sequence_scores is not None:
        score_values = sequence_scores.detach().cpu().to(torch.float32)
        candidate_probs = torch.softmax(score_values, dim=0).tolist()
        score_values = score_values.tolist()
    else:
        score_values = [0.0 for _ in range(generation.sequences.shape[0])]
        candidate_probs = [1.0 / max(generation.sequences.shape[0], 1) for _ in range(generation.sequences.shape[0])]

    merged = {}
    ordered = []
    for idx in range(generation.sequences.shape[0]):
        answer, gen_ids = _decode_single_continuation(
            processor=processor,
            input_ids=inputs.input_ids,
            sequence_ids=generation.sequences[idx : idx + 1],
        )
        normalized = normalize_answer_text(answer)
        candidate = {
            "rank": int(idx),
            "answer": answer,
            "normalized_answer": normalized,
            "sequence_score": float(score_values[idx]),
            "candidate_prob": float(candidate_probs[idx]),
            "generated_token_ids": [int(token_id) for token_id in gen_ids[0].tolist()],
        }

        key = normalized if normalized else "<empty>"
        if key in merged:
            merged[key]["candidate_prob"] += candidate["candidate_prob"]
            if candidate["sequence_score"] > merged[key]["sequence_score"]:
                merged[key]["sequence_score"] = candidate["sequence_score"]
                merged[key]["answer"] = candidate["answer"]
                merged[key]["generated_token_ids"] = candidate["generated_token_ids"]
        else:
            merged[key] = candidate
            ordered.append(key)

    merged_candidates = [merged[key] for key in ordered]
    merged_candidates.sort(key=lambda x: (x["candidate_prob"], x["sequence_score"]), reverse=True)
    for rank, candidate in enumerate(merged_candidates):
        candidate["rank"] = int(rank)
    return merged_candidates[:candidate_topk]


def _logprob_to_confidence(avg_token_logprob):
    """
    Map average token log-prob to [0,1] confidence.
    """

    if avg_token_logprob is None:
        return 0.5
    return float(np.clip(np.exp(np.clip(avg_token_logprob, -20.0, 0.0)), 0.0, 1.0))


def generate_qwen_answer_with_confidence(
    model,
    processor,
    messages,
    max_new_tokens=20,
    candidate_topk=1,
    trace_topk=5,
    trace_steps=5,
    include_generation_trace=False,
    enable_clean_filter=False,
    enable_quality_rerank=False,
):
    """
    Run generation and extract answer + token-score confidence with safe fallback.
    """

    inputs = prepare_qwen2_5_input(messages, processor).to(model.device, torch.bfloat16)
    num_img_tokens = int((inputs.input_ids[0] == QWEN_IMAGE_TOKEN_ID).sum().item())

    fallback_used = False
    avg_token_logprob = None
    token_logprobs = []
    generated_token_ids = []
    generated_tokens = []
    step_top_tokens = []
    answer_candidates = []

    old_output_attentions = getattr(getattr(model, "config", None), "output_attentions", None)
    if old_output_attentions is not None:
        model.config.output_attentions = False

    try:
        with torch.inference_mode():
            generation = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                output_attentions=False,
            )
        answer, gen_ids = _decode_generated_text(processor, inputs.input_ids, generation.sequences)
        avg_token_logprob = _calc_avg_token_logprob(generation.scores, gen_ids)
        generated_token_ids = [int(token_id) for token_id in gen_ids[0].tolist()]
        generated_tokens = processor.tokenizer.convert_ids_to_tokens(generated_token_ids)
        token_logprobs = _calc_token_logprobs(generation.scores, gen_ids)
        if include_generation_trace:
            step_top_tokens = _extract_step_top_tokens(
                generation.scores,
                processor.tokenizer,
                top_k=trace_topk,
                max_steps=trace_steps,
            )
    except TypeError:
        fallback_used = True
        with torch.inference_mode():
            generation_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_attentions=False,
            )
        answer, _ = _decode_generated_text(processor, inputs.input_ids, generation_ids)
    finally:
        if old_output_attentions is not None:
            model.config.output_attentions = old_output_attentions

    answer = clean_generated_answer_text(answer)
    normalized_answer = normalize_answer_text(answer)
    text_confidence = _logprob_to_confidence(avg_token_logprob)
    answer_candidates = _build_answer_candidates(
        model=model,
        processor=processor,
        inputs=inputs,
        max_new_tokens=max_new_tokens,
        candidate_topk=candidate_topk,
    )
    if not answer_candidates:
        answer_candidates = [
            {
                "rank": 0,
                "answer": answer,
                "normalized_answer": normalized_answer,
                "sequence_score": float(avg_token_logprob if avg_token_logprob is not None else 0.0),
                "candidate_prob": 1.0,
                "generated_token_ids": generated_token_ids,
            }
        ]

    greedy_key = normalized_answer or "<empty>"
    candidate_keys = {
        candidate.get("normalized_answer", "") or "<empty>"
        for candidate in answer_candidates
    }
    if greedy_key not in candidate_keys:
        answer_candidates.append(
            {
                "rank": len(answer_candidates),
                "answer": answer,
                "normalized_answer": normalized_answer,
                "sequence_score": float(avg_token_logprob if avg_token_logprob is not None else 0.0),
                "candidate_prob": 0.0,
                "generated_token_ids": generated_token_ids,
            }
        )

    if answer_candidates:
        score_values = np.array(
            [float(candidate.get("sequence_score", 0.0)) for candidate in answer_candidates],
            dtype=np.float64,
        )
        score_values = score_values - float(np.max(score_values))
        probs = np.exp(score_values)
        probs = probs / max(float(probs.sum()), 1e-12)
        for candidate, prob in zip(answer_candidates, probs.tolist()):
            candidate["candidate_prob"] = float(prob)

    # Qwen evidence keeps the direct greedy generation as the primary answer.
    # Beam/top-k candidates are preserved only as candidate-level support for
    # downstream fusion; they must not overwrite raw/crop evidence answers.
    answer_candidates, _, _ = filter_answer_candidates(
        answer_candidates=answer_candidates,
        fallback_answer=answer,
        enable_clean_filter=enable_clean_filter,
        enable_quality_rerank=enable_quality_rerank,
    )

    return {
        "answer": answer,
        "normalized_answer": normalized_answer,
        "avg_token_logprob": avg_token_logprob,
        "text_confidence": text_confidence,
        "num_img_tokens": num_img_tokens,
        "fallback_used": fallback_used,
        "answer_candidates": answer_candidates,
        "generation_trace": {
            "generated_token_ids": generated_token_ids,
            "generated_tokens": generated_tokens,
            "token_logprobs": token_logprobs,
            "step_top_tokens": step_top_tokens,
        },
    }


def answer_consistency_score(a, b):
    """
    Pairwise answer consistency used in cross-evidence agreement.
    """

    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.8
    sim = difflib.SequenceMatcher(None, a, b).ratio()
    if sim >= 0.6:
        return float(sim)
    return 0.0


def build_consistency(normalized_answers):
    """
    Build pairwise consistency matrix and per-evidence consistency scores.
    """

    n = len(normalized_answers)
    matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    if n == 0:
        return matrix, []
    if n == 1:
        return [[1.0]], [1.0]

    for i in range(n):
        for j in range(i, n):
            if i == j:
                score = 1.0
            else:
                score = answer_consistency_score(normalized_answers[i], normalized_answers[j])
            matrix[i][j] = score
            matrix[j][i] = score

    consistency_scores = []
    for i in range(n):
        row_sum = sum(matrix[i]) - matrix[i][i]
        consistency_scores.append(float(row_sum / max(n - 1, 1)))
    return matrix, consistency_scores


def evidence_strength(text_confidence, visual_confidence, consistency_score, alpha, beta, gamma):
    """
    Weighted evidence strength scalar.
    """

    return float(alpha * text_confidence + beta * visual_confidence + gamma * consistency_score)
