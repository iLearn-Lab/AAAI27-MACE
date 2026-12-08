"""MACE evidence generation for Qwen2.5-VL and LLaVA-1.5."""

import gc
import math
import re
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from .evidence import (
    attention_mass_in_bbox,
    bbox_iou,
    build_consistency,
    clamp_bbox,
    clean_generated_answer_text,
    expand_bbox,
    filter_answer_candidates,
    generate_qwen_answer_with_confidence,
    normalize_answer_text,
    propose_component_bboxes_from_map,
    propose_peak_bboxes_from_map,
    propose_topk_bboxes_from_att_map,
)
from .llava import (
    gradient_attention_llava,
    pure_gradient_llava,
    rel_attention_llava,
)
from .qwen import (
    ATT_LAYER,
    gradient_attention_qwen2_5,
    pure_gradient_qwen2_5,
    rel_attention_qwen2_5_multi_layers,
)
from .vision_utils import (
    bbox_from_att_image_adaptive,
    encode_base64,
    high_res,
)


def _parse_float_list(csv_text):
    """
    Parse comma-separated float list from argparse string.
    """

    if not csv_text:
        return []
    values = []
    for item in csv_text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    return values


def _parse_int_list(csv_text):
    """
    Parse comma-separated int list from argparse string.
    """

    if not csv_text:
        return []
    values = []
    for item in csv_text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    return values


def _qwen_messages_from_images(images, prompt):
    """
    Build Qwen chat messages from one or multiple PIL images.
    """

    content = []
    for image in images:
        image_str = encode_base64(image)
        content.append({"type": "image", "image": f"data:image;base64,{image_str}"})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _build_short_answer_prompt(model_name, question, num_images=1, strict_mode=False, yes_no=False):
    """
    Build model-specific short-answer prompts for evidence generation.
    """
    if yes_no:
        instruction = 'Answer only yes or no. Do not explain. Do not output any other text.'
    elif strict_mode:
        instruction = 'Answer using only the final answer as a single word or short phrase. Do not explain. Do not output JSON, labels, line breaks, or extra text.'
    else:
        instruction = 'Answer the question using a single word or phrase.'
    if model_name == 'llava':
        image_tokens = '\n'.join(['<image>'] * max(1, num_images))
        return f'USER: {image_tokens}\n{question} {instruction}\nASSISTANT:'
    return f'{question} {instruction}'


def _build_llava_dual_view_prompt(question, strict_mode=False, yes_no=False):
    if yes_no:
        instruction = "Answer only yes or no. Do not explain. Do not output any other text."
    elif strict_mode:
        instruction = (
            "Answer using only the final answer as a single word or short phrase. "
            "Do not explain. Do not output JSON, labels, line breaks, or extra text."
        )
    else:
        instruction = "Answer the question using a single word or phrase."
    return (
        "USER: <image>\n"
        "The image contains two views: the top half is the full image and the bottom half "
        "is a cropped local view. Use both views to answer.\n"
        f"{question} {instruction}\n"
        "ASSISTANT:"
    )


def _build_llava_docvqa_crop_dominant_prompt(question, strict_mode=False):
    if strict_mode:
        instruction = (
            "Answer using only the final answer as a single word or short phrase. "
            "Do not explain. Do not output JSON, labels, line breaks, or extra text."
        )
    else:
        instruction = "Answer the question using a single word or phrase."
    return (
        "USER: <image>\n"
        "The image contains two views of the same document: a small full-page "
        "overview at the top and a large zoomed-in crop below. Read the large "
        "crop carefully for the answer and use the overview only for context.\n"
        f"{question} {instruction}\n"
        "ASSISTANT:"
    )


def _build_llava_docvqa_crop_main_inset_prompt(question, strict_mode=False):
    if strict_mode:
        instruction = (
            "Answer using only the final answer as a single word or short phrase. "
            "Do not explain. Do not output JSON, labels, line breaks, or extra text."
        )
    else:
        instruction = "Answer the question using a single word or phrase."
    return (
        "USER: <image>\n"
        "The large image is a zoomed local region from the document. "
        "The small top-right inset is the full original document for context. "
        "Read the large local region carefully and use the inset only for context.\n"
        f"{question} {instruction}\n"
        "ASSISTANT:"
    )


def _build_llava_docvqa_exact_prompt(question, local_dualview=False):
    instruction = (
        "Read and copy the exact answer shown in the document. Preserve every "
        "digit, decimal point, punctuation mark, currency sign, and percent sign. "
        "Return only the answer with no explanation."
    )
    if local_dualview:
        context = (
            "The image contains two views of the same document: the full page "
            "on top and a zoomed local region below. Use the full page for "
            "context and read the local region carefully."
        )
        return (
            "USER: <image>\n"
            f"{context}\n{question} {instruction}\n"
            "ASSISTANT:"
        )
    return (
        "USER: <image>\n"
        f"{question} {instruction}\n"
        "ASSISTANT:"
    )


def _build_llava_native_two_image_prompt(question, strict_mode=False, yes_no=False, style="posthoc"):
    if yes_no:
        instruction = "Answer only yes or no. Do not explain. Do not output any other text."
    elif strict_mode:
        instruction = (
            "Answer using only the final answer as a single word or short phrase. "
            "Do not explain. Do not output JSON, labels, line breaks, or extra text."
        )
    else:
        instruction = "Answer the question using a single word or phrase."
    if style == "simple":
        return (
            "<image><image>\n"
            f"USER: {question} {instruction}\n"
            "ASSISTANT:"
        )
    if style == "labeled":
        return (
            "USER: Full original image:\n<image>\n"
            "Cropped local region from the original image:\n<image>\n"
            f"{question} {instruction}\n"
            "ASSISTANT:"
        )
    return (
        "USER: <image>\n<image>\n"
        "You are given two images. The first image is the full original image, "
        "and the second image is a cropped local region from the first image. "
        "Use both images to answer.\n"
        f"{question} {instruction}\n"
        "ASSISTANT:"
    )


def _build_llava_vicrop_single_image_prompt(question):
    """Exact single-image prompt used by ViCrop for inference and localization."""

    return (
        "<image>\n"
        f"USER: {question} Answer the question using a single word or phrase.\n"
        "ASSISTANT:"
    )


def _use_llava_vstar_vicrop_compatible_dual(model_name, args):
    """Keep the ViCrop-compatible path isolated to LLaVA/VSTAR native dual-image runs."""

    return (
        model_name == "llava"
        and getattr(args, "task", "") == "vstar"
        and _resolve_llava_local_view_mode(args) == "native_two_image"
        and bool(int(getattr(args, "llava_vstar_vicrop_compatible_dual", 0) or 0))
    )


def _use_llava_docvqa_vstar_prompt_dual(model_name, args):
    """Use VSTAR's token order only for the isolated LLaVA/DocVQA experiment."""

    return (
        model_name == "llava"
        and getattr(args, "task", "") == "docvqa"
        and _resolve_llava_local_view_mode(args) == "native_two_image"
        and bool(int(getattr(args, "llava_docvqa_vstar_prompt_dual", 0) or 0))
    )


def _resolve_llava_vstar_input_variant(args):
    return getattr(args, "llava_vstar_input_variant", "full_crop")


def _preprocess_llava_vstar_crop(crop_image, args):
    """Input-only crop processing, scoped by the caller to LLaVA/VSTAR."""

    mode = getattr(args, "llava_vstar_crop_preprocess", "none")
    result = crop_image.convert("RGB")
    if mode in {"autocontrast", "autocontrast_sharpen"}:
        result = ImageOps.autocontrast(result, cutoff=1)
    if mode in {"sharpen", "autocontrast_sharpen"}:
        result = result.filter(ImageFilter.UnsharpMask(radius=1.2, percent=140, threshold=3))
    return result


def _build_llava_vstar_inputopt_prompt(question, args):
    """Build a two-image prompt without changing MACE evidence or fusion logic."""

    variant = _resolve_llava_vstar_input_variant(args)
    instruction = "Answer the question using a single word or phrase."
    if variant in {"full_crop", "crop_full"}:
        return f"<image><image>\nUSER: {question} {instruction}\nASSISTANT:"
    if variant == "full_crop_labeled":
        context = (
            "The first image is the full original image. The second image is a zoomed-in "
            "crop from the first image. Use the crop for fine details and the full image for context."
        )
    elif variant == "crop_full_labeled":
        context = (
            "The first image is a zoomed-in crop. The second image is the full original image. "
            "Use the crop for fine details and the full image for context."
        )
    elif variant == "crop_full_focus":
        context = (
            "Focus first on the zoomed-in crop in the first image. Use the full original image "
            "in the second image only as additional context."
        )
    else:
        raise ValueError(f"Unsupported LLaVA/VSTAR input variant: {variant}")
    return f"<image><image>\nUSER: {context}\n{question} {instruction}\nASSISTANT:"


def _fit_image_to_box(image, box_size, background=(255, 255, 255)):
    box_w, box_h = box_size
    if image.width <= 0 or image.height <= 0:
        return Image.new("RGB", box_size, background)
    scale = min(box_w / image.width, box_h / image.height)
    new_size = (
        max(1, int(round(image.width * scale))),
        max(1, int(round(image.height * scale))),
    )
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
    resized = image.resize(new_size, resample)
    canvas = Image.new("RGB", box_size, background)
    paste_xy = ((box_w - resized.width) // 2, (box_h - resized.height) // 2)
    canvas.paste(resized, paste_xy)
    return canvas


def _build_llava_dual_view_image(full_image, crop_image, canvas_size=336):
    half_h = canvas_size // 2
    full_panel = _fit_image_to_box(full_image, (canvas_size, half_h))
    crop_panel = _fit_image_to_box(crop_image, (canvas_size, canvas_size - half_h))
    combined = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
    combined.paste(full_panel, (0, 0))
    combined.paste(crop_panel, (0, half_h))
    return combined


def _build_llava_docvqa_crop_dominant_image(full_image, crop_image, canvas_size=336):
    full_h = max(1, int(round(canvas_size * 0.25)))
    crop_h = max(1, canvas_size - full_h)
    full_panel = _fit_image_to_box(full_image, (canvas_size, full_h))
    crop_panel = _fit_image_to_box(crop_image, (canvas_size, crop_h))
    combined = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
    combined.paste(full_panel, (0, 0))
    combined.paste(crop_panel, (0, full_h))
    return combined


def _build_crop_main_inset_image(full_image, crop_image, canvas_size=336):
    combined = _fit_image_to_box(crop_image, (canvas_size, canvas_size))
    inset_size = max(1, canvas_size // 3)
    inset = _fit_image_to_box(full_image, (inset_size, inset_size), background=(245, 245, 245))
    combined.paste(inset, (canvas_size - inset_size, 0))
    return combined


def _resolve_llava_local_view_mode(args):
    return getattr(args, "llava_local_view_mode", "dualview")


def _build_local_view_inputs(model_name, image, crop_image, args):
    if model_name == 'llava':
        mode = _resolve_llava_local_view_mode(args)
        if mode == 'native_two_image':
            if _use_llava_vstar_vicrop_compatible_dual(model_name, args) or _use_llava_docvqa_vstar_prompt_dual(model_name, args):
                processed_crop = _preprocess_llava_vstar_crop(crop_image, args) if _use_llava_vstar_vicrop_compatible_dual(model_name, args) else crop_image.convert('RGB')
                variant = _resolve_llava_vstar_input_variant(args)
                if variant in {'crop_full', 'crop_full_labeled', 'crop_full_focus'}:
                    return [processed_crop, image]
                return [image, processed_crop]
            return [image, crop_image]
        if mode == 'crop_only':
            return [crop_image]
        if mode == 'crop_dominant_concat':
            return [_build_llava_docvqa_crop_dominant_image(image, crop_image)]
        if mode == 'crop_main_inset':
            return [_build_crop_main_inset_image(image, crop_image, canvas_size=336)]
        return [_build_llava_dual_view_image(image, crop_image)]
    return [image, crop_image]


def _build_qwen_local_prompt(question, strict_mode=False):
    """
    Build a dual-view local-evidence prompt for Qwen.
    """

    if strict_mode:
        instruction = (
            "Answer using only the final answer as a single word or short phrase. "
            "Do not explain. Do not output JSON, labels, line breaks, or extra text."
        )
    else:
        instruction = "Answer the question using a single word or phrase."

    return (
        "You are given two images. The first image is the full original image, "
        "and the second image is a cropped local region that may contain the key detail. "
        "Use both images to answer. "
        f"{question} "
        f"{instruction}"
    )


def _build_qwen_yes_no_prompt(question):
    """
    Build a binary-answer prompt for yes/no benchmarks.
    """

    return (
        f"{question} "
        "Answer only yes or no. Do not explain. Do not output any other text."
    )


def _resolve_local_max_new_tokens(args):
    """
    Resolve local evidence max_new_tokens override.
    """

    local_max_new_tokens = int(getattr(args, "ds_local_max_new_tokens", 0) or 0)
    if local_max_new_tokens > 0:
        return local_max_new_tokens
    return int(args.ds_max_new_tokens)


def _resolve_local_answer_topk(args):
    """
    Resolve local evidence answer top-k override.
    """

    local_answer_topk = int(getattr(args, "ds_local_answer_topk", 0) or 0)
    if local_answer_topk > 0:
        return local_answer_topk
    return int(args.ds_answer_topk)


def _calc_model_avg_token_logprob(scores, gen_ids):
    if scores is None or len(scores) == 0 or gen_ids is None or gen_ids.shape[1] == 0:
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


def _calc_model_token_logprobs(scores, gen_ids):
    if scores is None or len(scores) == 0 or gen_ids is None or gen_ids.shape[1] == 0:
        return []

    logprobs = []
    steps = min(len(scores), gen_ids.shape[1])
    for step in range(steps):
        token_id = int(gen_ids[0, step].item())
        step_logprob = torch.log_softmax(scores[step][0].to(torch.float32), dim=-1)[token_id].item()
        logprobs.append(float(step_logprob))
    return logprobs


def _model_logprob_to_confidence(avg_token_logprob):
    if avg_token_logprob is None:
        return 0.5
    return float(np.clip(np.exp(np.clip(avg_token_logprob, -20.0, 0.0)), 0.0, 1.0))


def _count_llava_image_tokens(inputs, model):
    input_ids = getattr(inputs, "input_ids", None)
    if input_ids is None:
        return 0
    image_token_index = int(getattr(getattr(model, "config", None), "image_token_index", 32000))
    return int((input_ids == image_token_index).sum().item())


def _prepare_standard_model_inputs(model_name, processor, images, prompt, model):
    image_input = images if len(images) > 1 else images[0]
    inputs = processor(images=image_input, text=prompt, return_tensors='pt', padding=True)
    if model_name == 'llava':
        expected_tokens = 576 * max(1, len(images))
        actual_tokens = _count_llava_image_tokens(inputs, model)
        if actual_tokens != expected_tokens and len(images) > 1:
            fallback_prompt = f"USER: {' '.join(['<image>'] * len(images))}\n{prompt.replace('<image>', '').replace('USER:', '').strip()}"
            inputs = processor(images=image_input, text=fallback_prompt, return_tensors='pt', padding=True)
            actual_tokens = _count_llava_image_tokens(inputs, model)
        if actual_tokens != expected_tokens:
            raise ValueError(f'LLaVA image-token mismatch before generation: expected {expected_tokens}, got {actual_tokens}. num_images={len(images)}')
    return inputs.to(model.device, torch.bfloat16)


def _extract_standard_generated_ids(model_name, inputs, sequences):
    input_ids = getattr(inputs, 'input_ids', None)
    if input_ids is None and isinstance(inputs, dict):
        input_ids = inputs.get('input_ids', None)
    if model_name in {'llava', 'llava_ov2'} and input_ids is not None and (sequences.shape[1] >= input_ids.shape[1]):
        return sequences[:, input_ids.shape[1]:]
    return sequences


def _decode_standard_generated_text(model_name, processor, inputs, sequences):
    gen_ids = _extract_standard_generated_ids(model_name, inputs, sequences)
    decoder = getattr(processor, "batch_decode", None)
    if decoder is None and hasattr(processor, "tokenizer"):
        decoder = processor.tokenizer.batch_decode
    text = decoder(
        gen_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    if model_name == "llava" and "ASSISTANT:" in text:
        text = text.split("ASSISTANT:", 1)[1]
    return text, gen_ids


def _generate_llava_vicrop_compatible_dual_answer_with_confidence(
    model,
    processor,
    images,
    prompt,
    max_new_tokens=20,
    candidate_topk=1,
    trace_topk=5,
    trace_steps=5,
    include_generation_trace=False,
):
    """Generate exactly like ViCrop while retaining confidence metadata for MACE fusion.

    ViCrop performs one deterministic greedy decode over ``[full_image, crop]`` and
    decodes the complete sequence before splitting at ``ASSISTANT:``.  In particular,
    it does not replace that answer with a separately generated beam candidate.
    """

    if len(images) != 2:
        raise ValueError(
            "ViCrop-compatible LLaVA generation requires exactly two images "
            f"(full image then crop), got {len(images)}."
        )
    inputs = processor(
        images=images,
        text=prompt,
        return_tensors="pt",
        padding=True,
    ).to(model.device, torch.bfloat16)
    actual_tokens = _count_llava_image_tokens(inputs, model)
    if actual_tokens != 1152:
        raise ValueError(
            "ViCrop-compatible LLaVA image-token mismatch: "
            f"expected 1152 for two images, got {actual_tokens}."
        )

    generation = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
    )
    full_text = processor.batch_decode(
        generation.sequences,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    raw_answer = full_text.split("ASSISTANT:", 1)[-1].strip()
    answer = clean_generated_answer_text(raw_answer)
    normalized_answer = normalize_answer_text(answer)

    gen_ids = _extract_standard_generated_ids("llava", inputs, generation.sequences)
    avg_token_logprob = _calc_model_avg_token_logprob(generation.scores, gen_ids)
    token_logprobs = _calc_model_token_logprobs(generation.scores, gen_ids)
    generated_token_ids = [int(token_id) for token_id in gen_ids[0].tolist()]
    tokenizer = getattr(processor, "tokenizer", None)
    generated_tokens = (
        tokenizer.convert_ids_to_tokens(generated_token_ids) if tokenizer is not None else []
    )
    step_top_tokens = []
    if include_generation_trace:
        step_top_tokens = _extract_standard_step_top_tokens(
            generation.scores,
            tokenizer,
            top_k=trace_topk,
            max_steps=trace_steps,
        )

    greedy_candidate = {
        "rank": 0,
        "answer": answer,
        "normalized_answer": normalized_answer,
        "sequence_score": float(avg_token_logprob if avg_token_logprob is not None else 0.0),
        "candidate_prob": 1.0,
        "generated_token_ids": generated_token_ids,
        "is_vicrop_greedy": True,
    }
    beam_candidates = _build_standard_answer_candidates(
        model_name="llava",
        model=model,
        processor=processor,
        inputs=inputs,
        max_new_tokens=max_new_tokens,
        candidate_topk=candidate_topk,
    )
    for candidate in beam_candidates:
        candidate["is_vicrop_greedy"] = bool(
            candidate.get("normalized_answer", "") == normalized_answer
        )
    option_candidates = _llava_vstar_option_candidates_from_logits(
        logits=generation.scores[0][0].detach().to(torch.float32),
        tokenizer=tokenizer,
        candidate_topk=candidate_topk,
        required_answer=normalized_answer,
    )
    # Use crop-sensitive, equal-length A/B/C/D likelihoods for formal fusion.
    # Free-text beams are retained below for audit, but their length-normalized
    # scores are not a valid MCQ distribution on this LLaVA/VSTAR path.
    answer_candidates = option_candidates or [greedy_candidate]

    result = {
        "answer": answer,
        "normalized_answer": normalized_answer,
        "avg_token_logprob": avg_token_logprob,
        "text_confidence": _model_logprob_to_confidence(avg_token_logprob),
        "num_img_tokens": 1152,
        "fallback_used": False,
        # Preserve all MACE beam candidates, but never let them overwrite the
        # ViCrop-compatible greedy answer stored above.
        "answer_candidates": answer_candidates,
        "generation_trace": {
            "generated_token_ids": generated_token_ids,
            "generated_tokens": generated_tokens,
            "token_logprobs": token_logprobs,
            "step_top_tokens": step_top_tokens,
            "vicrop_raw_answer": raw_answer,
            "vicrop_full_decoded_text": full_text,
            "beam_candidates_preserved": bool(beam_candidates),
            "beam_answer_candidates": beam_candidates,
            "candidate_distribution_type": "vstar_exact_option_first_token",
        },
    }
    del generation, gen_ids, inputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _extract_standard_step_top_tokens(scores, tokenizer, top_k=5, max_steps=5):
    if scores is None or tokenizer is None:
        return []

    traces = []
    for step, score_tensor in enumerate(scores[:max_steps]):
        probs = torch.softmax(score_tensor[0].to(torch.float32), dim=-1)
        top_probs, top_ids = torch.topk(probs, k=min(top_k, probs.shape[-1]))
        traces.append(
            {
                "step": int(step),
                "top_tokens": [
                    {
                        "token_id": int(token_id),
                        "token": tokenizer.decode([int(token_id)]),
                        "prob": float(prob),
                    }
                    for token_id, prob in zip(top_ids.tolist(), top_probs.tolist())
                ],
            }
        )
    return traces


def _build_standard_answer_candidates(model_name, model, processor, inputs, max_new_tokens, candidate_topk):
    if candidate_topk <= 1:
        return []
    try:
        generation = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=candidate_topk, num_return_sequences=candidate_topk, return_dict_in_generate=True, output_scores=True)
    except TypeError:
        return []
    sequence_scores = getattr(generation, 'sequences_scores', None)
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
        answer, gen_ids = _decode_standard_generated_text(model_name=model_name, processor=processor, inputs=inputs, sequences=generation.sequences[idx:idx + 1])
        answer = clean_generated_answer_text(answer)
        normalized = normalize_answer_text(answer)
        candidate = {'rank': int(idx), 'answer': answer, 'normalized_answer': normalized, 'sequence_score': float(score_values[idx]), 'candidate_prob': float(candidate_probs[idx]), 'generated_token_ids': [int(token_id) for token_id in gen_ids[0].tolist()]}
        key = normalized if normalized else '<empty>'
        if key in merged:
            merged[key]['candidate_prob'] += candidate['candidate_prob']
            if candidate['sequence_score'] > merged[key]['sequence_score']:
                merged[key]['sequence_score'] = candidate['sequence_score']
                merged[key]['answer'] = candidate['answer']
                merged[key]['generated_token_ids'] = candidate['generated_token_ids']
        else:
            merged[key] = candidate
            ordered.append(key)
    merged_candidates = [merged[key] for key in ordered]
    merged_candidates.sort(key=lambda x: (x['candidate_prob'], x['sequence_score']), reverse=True)
    for rank, candidate in enumerate(merged_candidates):
        candidate['rank'] = int(rank)
    result = merged_candidates[:candidate_topk]
    return result


def _generate_standard_answer_with_confidence(model_name, model, processor, images, prompt, max_new_tokens=20, candidate_topk=1, trace_topk=5, trace_steps=5, include_generation_trace=False, enable_clean_filter=False, enable_quality_rerank=False):
    inputs = _prepare_standard_model_inputs(model_name, processor, images, prompt, model)
    fallback_used = False
    avg_token_logprob = None
    token_logprobs = []
    generated_token_ids = []
    generated_tokens = []
    step_top_tokens = []
    try:
        generation = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, return_dict_in_generate=True, output_scores=True)
        answer, gen_ids = _decode_standard_generated_text(model_name, processor, inputs, generation.sequences)
        avg_token_logprob = _calc_model_avg_token_logprob(generation.scores, gen_ids)
        token_logprobs = _calc_model_token_logprobs(generation.scores, gen_ids)
        generated_token_ids = [int(token_id) for token_id in gen_ids[0].tolist()]
        tokenizer = getattr(processor, 'tokenizer', None)
        if tokenizer is not None:
            generated_tokens = tokenizer.convert_ids_to_tokens(generated_token_ids)
        if include_generation_trace:
            step_top_tokens = _extract_standard_step_top_tokens(generation.scores, tokenizer, top_k=trace_topk, max_steps=trace_steps)
    except TypeError:
        fallback_used = True
        generation_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer, gen_ids = _decode_standard_generated_text(model_name, processor, inputs, generation_ids)
        generated_token_ids = [int(token_id) for token_id in gen_ids[0].tolist()]
    answer = clean_generated_answer_text(answer)
    normalized_answer = normalize_answer_text(answer)
    text_confidence = _model_logprob_to_confidence(avg_token_logprob)
    answer_candidates = _build_standard_answer_candidates(model_name=model_name, model=model, processor=processor, inputs=inputs, max_new_tokens=max_new_tokens, candidate_topk=candidate_topk)
    if not answer_candidates:
        answer_candidates = [{'rank': 0, 'answer': answer, 'normalized_answer': normalized_answer, 'sequence_score': float(avg_token_logprob if avg_token_logprob is not None else 0.0), 'candidate_prob': 1.0, 'generated_token_ids': generated_token_ids}]
    answer_candidates, answer, normalized_answer = filter_answer_candidates(answer_candidates=answer_candidates, fallback_answer=answer, enable_clean_filter=enable_clean_filter, enable_quality_rerank=enable_quality_rerank)
    num_img_tokens = _standard_num_img_tokens_from_inputs(model_name, inputs, model, len(images))
    result_payload = {'answer': answer, 'normalized_answer': normalized_answer, 'avg_token_logprob': avg_token_logprob, 'text_confidence': text_confidence, 'num_img_tokens': num_img_tokens, 'fallback_used': fallback_used, 'answer_candidates': answer_candidates, 'generation_trace': {'generated_token_ids': generated_token_ids, 'generated_tokens': generated_tokens, 'token_logprobs': token_logprobs, 'step_top_tokens': step_top_tokens}}
    try:
        del generation
    except NameError:
        pass
    try:
        del generation_ids
    except NameError:
        pass
    try:
        del gen_ids
    except NameError:
        pass
    del inputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result_payload


def _standard_num_img_tokens(model_name, num_images):
    if model_name == 'llava':
        return int(576 * max(1, num_images))
    return 0


def _standard_num_img_tokens_from_inputs(model_name, inputs, model, num_images):
    return _standard_num_img_tokens(model_name, num_images)


def _normalize_vstar_option_letter(answer):
    match = re.match(r"^\s*[\(\[]?([A-Da-d])[\)\].:]?(?:\s|$)", str(answer or ""))
    return match.group(1).lower() if match else ""


def _llava_vstar_option_candidates_from_logits(
    logits,
    tokenizer,
    candidate_topk=3,
    required_answer="",
):
    """Build an exact one-token A/B/C/D distribution from next-token logits.

    LLaVA-1.5's tokenizer represents the canonical first answer tokens as
    ``▁A``/``▁B``/``▁C``/``▁D``.  Prefix variants such as ``" A"`` and
    ``"(A"`` start with shared whitespace/parenthesis tokens, so taking a max
    over their *first* token creates artificial ties between different options.
    Score only the canonical letter token that generation actually emits.
    """

    if tokenizer is None or logits is None:
        return []
    letters = ["A", "B", "C", "D"]
    scores = []
    canonical_token_ids = []
    for letter in letters:
        encoded = tokenizer(letter, add_special_tokens=False)
        token_ids = getattr(encoded, "input_ids", encoded.get("input_ids", []))
        if len(token_ids) != 1:
            scores.append(torch.tensor(-1e9, device=logits.device))
            canonical_token_ids.append(None)
        else:
            token_id = int(token_ids[0])
            canonical_token_ids.append(token_id)
            scores.append(logits[token_id])

    score_tensor = torch.stack(scores)
    log_probs = torch.log_softmax(score_tensor, dim=0)
    probs = torch.softmax(score_tensor, dim=0)
    candidates = [
        {
            "rank": int(idx),
            "answer": letter,
            "normalized_answer": letter.lower(),
            "sequence_score": float(log_probs[idx].item()),
            "candidate_prob": float(probs[idx].item()),
            "generated_token_ids": [],
            "candidate_score_type": "first_token_option_logprob",
            "canonical_token_id": canonical_token_ids[idx],
        }
        for idx, letter in enumerate(letters)
    ]
    candidates.sort(
        key=lambda item: (item["candidate_prob"], item["sequence_score"]),
        reverse=True,
    )

    topk = max(1, min(int(candidate_topk or 1), len(candidates)))
    selected = candidates[:topk]
    required_letter = _normalize_vstar_option_letter(required_answer)
    if required_letter and all(item["normalized_answer"] != required_letter for item in selected):
        required_item = next(
            (item for item in candidates if item["normalized_answer"] == required_letter),
            None,
        )
        if required_item is not None:
            selected[-1] = required_item
            selected.sort(
                key=lambda item: (item["candidate_prob"], item["sequence_score"]),
                reverse=True,
            )

    for rank, candidate in enumerate(selected):
        candidate["rank"] = int(rank)
        candidate["is_vicrop_greedy"] = bool(
            required_letter and candidate["normalized_answer"] == required_letter
        )
    return selected


def _score_llava_vstar_option_candidates(
    model,
    processor,
    images,
    prompt,
    candidate_topk,
    required_answer="",
):
    """Score VSTAR options for an already generated evidence answer."""

    inputs = _prepare_standard_model_inputs("llava", processor, images, prompt, model)
    with torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1].detach().to(torch.float32)
    candidates = _llava_vstar_option_candidates_from_logits(
        logits=logits,
        tokenizer=getattr(processor, "tokenizer", None),
        candidate_topk=candidate_topk,
        required_answer=required_answer,
    )
    del outputs, inputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return candidates


def _calibrate_llava_vstar_candidate_temperature(candidates, temperature):
    """Temperature-calibrate A/B/C/D probabilities before fixed MACE fusion."""

    copied = [dict(candidate) for candidate in (candidates or [])]
    if not copied:
        return copied
    temperature = max(float(temperature), 1e-6)
    powered = [
        max(float(candidate.get("candidate_prob", 0.0)), 1e-12) ** (1.0 / temperature)
        for candidate in copied
    ]
    total = float(sum(powered))
    for candidate, value in zip(copied, powered):
        probability = float(value / max(total, 1e-12))
        candidate["candidate_prob"] = probability
        candidate["sequence_score"] = float(math.log(max(probability, 1e-12)))
        candidate["candidate_temperature"] = float(temperature)
    copied.sort(key=lambda item: float(item.get("candidate_prob", 0.0)), reverse=True)
    for rank, candidate in enumerate(copied):
        candidate["rank"] = int(rank)
    return copied


def _llava_vstar_candidate_temperature(args, source_type):
    if source_type == "original":
        return float(getattr(args, "llava_vstar_original_candidate_temperature", 1.0))
    if source_type in {"grad_att", "pure_grad"}:
        return float(getattr(args, "llava_vstar_gradient_candidate_temperature", 1.0))
    return float(getattr(args, "llava_vstar_attention_candidate_temperature", 1.0))


def _resolve_scale_names(expansions):
    """
    Map expansion ratios to readable scale names.
    """

    if not expansions:
        return []
    names = []
    total = len(expansions)
    for idx in range(total):
        if total >= 3 and idx == 0:
            names.append("tight")
        elif total >= 3 and idx == total // 2:
            names.append("medium")
        elif total >= 3 and idx == total - 1:
            names.append("loose")
        else:
            names.append(f"scale_{idx}")
    return names


def _run_qwen_crop_answer(model, processor, image, crop_bbox, prompt, args):
    """
    Run one Qwen answer generation for an image + crop pair.
    """

    crop_image = image.crop(tuple(crop_bbox))
    messages = _qwen_messages_from_images([image, crop_image], prompt)
    result = generate_qwen_answer_with_confidence(
        model=model,
        processor=processor,
        messages=messages,
        max_new_tokens=_resolve_local_max_new_tokens(args),
        candidate_topk=_resolve_local_answer_topk(args),
        trace_topk=args.ds_trace_topk,
        trace_steps=args.ds_trace_steps,
        include_generation_trace=bool(args.ds_include_generation_trace),
        enable_clean_filter=bool(getattr(args, "ds_enable_local_clean_filter", 0)),
        enable_quality_rerank=bool(getattr(args, "ds_enable_answer_quality_rerank", 0)),
    )
    return result


def _build_family_candidate_distributions(evidence_items):
    """
    Aggregate evidence-level candidate distributions into family/sample-level summaries.
    """

    family_raw = {}
    global_raw = {}

    for evidence in evidence_items:
        family = evidence.get("source_type", "unknown")
        family_raw.setdefault(family, defaultdict(float))
        evidence_weight = float(max(evidence.get("text_confidence", 0.0), 1e-8))

        candidates = evidence.get("answer_candidates") or [
            {
                "normalized_answer": evidence.get("normalized_answer", "") or "<empty>",
                "candidate_prob": 1.0,
            }
        ]
        for candidate in candidates:
            answer = normalize_answer_text(candidate.get("normalized_answer", "")) or "<empty>"
            prob = float(candidate.get("candidate_prob", 0.0))
            support = evidence_weight * prob
            family_raw[family][answer] += support
            global_raw[answer] = float(global_raw.get(answer, 0.0) + support)

    def normalize_support_map(raw_map):
        total = float(sum(raw_map.values()))
        if total <= 1e-8:
            return {k: float(v) for k, v in raw_map.items()}
        return {k: float(v / total) for k, v in raw_map.items()}

    family_distributions = {
        family: normalize_support_map(raw_map)
        for family, raw_map in family_raw.items()
    }
    global_distribution = normalize_support_map(global_raw)
    return family_distributions, global_distribution


def _high_res_docvqa_safe(map_func, image, prompt, general_prompt, model, processor):
    """Blockwise high-resolution attention with at least one block per axis."""

    resolution_threshold = 1024
    vertical_splits = max(1, int(np.ceil(image.size[1] / resolution_threshold)))
    horizontal_splits = max(
        1,
        int(vertical_splits * image.size[0] / max(image.size[1], 1)),
    )
    split_width = int(np.ceil(image.size[0] / horizontal_splits))
    split_height = int(np.ceil(image.size[1] / vertical_splits))
    attention_maps = []
    for row in range(vertical_splits):
        for column in range(horizontal_splits):
            split_image = image.crop(
                (
                    column * split_width,
                    row * split_height,
                    (column + 1) * split_width,
                    (row + 1) * split_height,
                )
            )
            attention_maps.append(
                map_func(
                    split_image,
                    prompt,
                    general_prompt,
                    model,
                    processor,
                )
            )
    return np.block(
        [
            attention_maps[offset : offset + horizontal_splits]
            for offset in range(
                0,
                horizontal_splits * vertical_splits,
                horizontal_splits,
            )
        ]
    )


def _compute_ds_attention_maps(model_name, image, prompt, general_prompt, model, processor, requested_layers, args=None):
    if model_name == 'qwen2_5':
        qwen_base_layer = 22
        if not requested_layers:
            requested_layers = [qwen_base_layer]
        if qwen_base_layer not in requested_layers:
            requested_layers = [qwen_base_layer] + requested_layers
        layer_to_att_map = rel_attention_qwen2_5_multi_layers(image=image, prompt=prompt, general_prompt=general_prompt, model=model, processor=processor, layer_ids=requested_layers)
        base_layer = qwen_base_layer if qwen_base_layer in layer_to_att_map else list(layer_to_att_map.keys())[0]
        grad_att_map = gradient_attention_qwen2_5(image=image, prompt=prompt, general_prompt=general_prompt, model=model, processor=processor)
        pure_grad_map = pure_gradient_qwen2_5(image=image, prompt=prompt, general_prompt=general_prompt, model=model, processor=processor)
        return (layer_to_att_map, base_layer, grad_att_map, pure_grad_map)
    if model_name == 'llava':
        base_layer = 14
        use_highres_relatt = bool(args is not None and (getattr(args, 'task', '') == 'vstar' and int(getattr(args, 'llava_vstar_highres_relatt', 0) or 0) or (getattr(args, 'task', '') == 'docvqa' and int(getattr(args, 'llava_docvqa_highres_relatt', 0) or 0))))
        if use_highres_relatt:
            high_res_function = _high_res_docvqa_safe if getattr(args, 'task', '') == 'docvqa' else high_res
            base_att_map = high_res_function(rel_attention_llava, image, prompt, general_prompt, model, processor)
        else:
            base_att_map = rel_attention_llava(image, prompt, general_prompt, model, processor)
        grad_att_map = gradient_attention_llava(image, prompt, general_prompt, model, processor)
        pure_grad_map = pure_gradient_llava(image, prompt, general_prompt, model, processor)
        return ({base_layer: base_att_map}, base_layer, grad_att_map, pure_grad_map)
    raise ValueError(f'Unsupported ds_multi_evidence model: {model_name}')


def _run_ds_crop_answer(model_name, model, processor, image, crop_bbox, prompt, args):
    crop_image = image.crop(tuple(crop_bbox))
    if model_name == "qwen2_5":
        return _run_qwen_crop_answer(
            model=model,
            processor=processor,
            image=image,
            crop_bbox=crop_bbox,
            prompt=prompt,
            args=args,
        )
    local_images = _build_local_view_inputs(model_name, image, crop_image, args)

    if _use_llava_vstar_vicrop_compatible_dual(model_name, args):
        return _generate_llava_vicrop_compatible_dual_answer_with_confidence(
            model=model,
            processor=processor,
            images=local_images,
            prompt=prompt,
            max_new_tokens=_resolve_local_max_new_tokens(args),
            candidate_topk=_resolve_local_answer_topk(args),
            trace_topk=args.ds_trace_topk,
            trace_steps=args.ds_trace_steps,
            include_generation_trace=bool(args.ds_include_generation_trace),
        )

    return _generate_standard_answer_with_confidence(
        model_name=model_name,
        model=model,
        processor=processor,
        images=local_images,
        prompt=prompt,
        max_new_tokens=_resolve_local_max_new_tokens(args),
        candidate_topk=_resolve_local_answer_topk(args),
        trace_topk=args.ds_trace_topk,
        trace_steps=args.ds_trace_steps,
        include_generation_trace=bool(args.ds_include_generation_trace),
        enable_clean_filter=bool(getattr(args, "ds_enable_local_clean_filter", 0)),
        enable_quality_rerank=bool(getattr(args, "ds_enable_answer_quality_rerank", 0)),
    )


def _run_llava_vstar_gradient_crop_only_answer(
    model,
    processor,
    image,
    crop_bbox,
    prompt,
    args,
):
    """Run a LLaVA/VSTAR gradient crop as one real image.

    The greedy answer remains the evidence answer.  A separate exact A/B/C/D
    distribution is attached for MACE fusion, so a free-text beam can never
    overwrite the greedy evidence used by the method.
    """

    crop_image = image.crop(tuple(crop_bbox))
    result = _generate_standard_answer_with_confidence(
        model_name="llava",
        model=model,
        processor=processor,
        images=[crop_image],
        prompt=prompt,
        max_new_tokens=_resolve_local_max_new_tokens(args),
        candidate_topk=1,
        trace_topk=args.ds_trace_topk,
        trace_steps=args.ds_trace_steps,
        include_generation_trace=bool(args.ds_include_generation_trace),
        enable_clean_filter=False,
        enable_quality_rerank=False,
    )
    option_candidates = _score_llava_vstar_option_candidates(
        model=model,
        processor=processor,
        images=[crop_image],
        prompt=prompt,
        candidate_topk=_resolve_local_answer_topk(args),
        required_answer=result.get("normalized_answer", result.get("answer", "")),
    )
    if option_candidates:
        result["answer_candidates"] = option_candidates
    trace = result.setdefault("generation_trace", {})
    trace["candidate_distribution_type"] = "vstar_exact_option_first_token"
    trace["gradient_input_mode"] = "crop_only"
    return result


def _run_qwen_ds_multi_evidence(image, question, model, processor, bbox_size, args):
    """
    Generate the Qwen2.5-VL evidence pool.

    Keep this path independent from non-Qwen model adapters so completed Qwen
    experiments remain reproducible.
    """

    if bool(getattr(args, "ds_yes_no_prompt", 0)):
        prompt = _build_qwen_yes_no_prompt(question)
        local_prompt = prompt
        attention_prompt = prompt
    else:
        prompt = f"{question} Answer the question using a single word or phrase."
        local_prompt = _build_qwen_local_prompt(
            question,
            strict_mode=bool(getattr(args, "ds_strict_local_prompt", 0)),
        )
        attention_prompt = prompt
    general_question = "Write a general description of the image."
    general_prompt = f"{general_question} Answer the question using a single word or phrase."

    ori_messages = _qwen_messages_from_images([image], prompt)
    ori_result = generate_qwen_answer_with_confidence(
        model=model,
        processor=processor,
        messages=ori_messages,
        max_new_tokens=args.ds_max_new_tokens,
        candidate_topk=args.ds_answer_topk,
        trace_topk=args.ds_trace_topk,
        trace_steps=args.ds_trace_steps,
        include_generation_trace=bool(args.ds_include_generation_trace),
        enable_clean_filter=bool(getattr(args, "ds_enable_original_clean_filter", 0)),
        enable_quality_rerank=bool(getattr(args, "ds_enable_answer_quality_rerank", 0)),
    )

    requested_layers = _parse_int_list(args.ds_layers)
    if not requested_layers:
        requested_layers = [ATT_LAYER]
    if ATT_LAYER not in requested_layers:
        requested_layers = [ATT_LAYER] + requested_layers

    attention_model = getattr(args, "qwen25_attention_model", model)

    layer_to_att_map = rel_attention_qwen2_5_multi_layers(
        image=image,
        prompt=attention_prompt,
        general_prompt=general_prompt,
        model=attention_model,
        processor=processor,
        layer_ids=requested_layers,
    )
    resolved_layers = list(layer_to_att_map.keys())
    base_layer = ATT_LAYER if ATT_LAYER in layer_to_att_map else resolved_layers[0]
    base_att_map = layer_to_att_map[base_layer]
    grad_att_map = gradient_attention_qwen2_5(
        image=image,
        prompt=prompt,
        general_prompt=general_prompt,
        model=attention_model,
        processor=processor,
    )
    pure_grad_map = pure_gradient_qwen2_5(
        image=image,
        prompt=prompt,
        general_prompt=general_prompt,
        model=attention_model,
        processor=processor,
    )
    model.zero_grad(set_to_none=True)
    if attention_model is not model:
        attention_model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bbox = bbox_from_att_image_adaptive(base_att_map, image.size, bbox_size)
    crop_image = image.crop(bbox)
    crop_result = generate_qwen_answer_with_confidence(
        model=model,
        processor=processor,
        messages=_qwen_messages_from_images([image, crop_image], local_prompt),
        max_new_tokens=_resolve_local_max_new_tokens(args),
        candidate_topk=_resolve_local_answer_topk(args),
        trace_topk=args.ds_trace_topk,
        trace_steps=args.ds_trace_steps,
        include_generation_trace=bool(args.ds_include_generation_trace),
        enable_clean_filter=bool(getattr(args, "ds_enable_local_clean_filter", 0)),
        enable_quality_rerank=bool(getattr(args, "ds_enable_answer_quality_rerank", 0)),
    )

    evidence_items = []
    max_evidences = max(1, args.ds_max_evidences)
    evidence_id = 0

    def append_evidence(source_type, answer_result, layer_id=None, bbox_xyxy=None, scale_type=None, att_map=None):
        nonlocal evidence_id
        if len(evidence_items) >= max_evidences:
            return
        if bbox_xyxy is None:
            visual_conf = 0.5
            bbox_payload = None
        else:
            bbox_xyxy = clamp_bbox(bbox_xyxy, image.size)
            bbox_payload = bbox_xyxy
            visual_conf = attention_mass_in_bbox(att_map=att_map, bbox=bbox_xyxy, image_size=image.size)
        evidence_items.append(
            {
                "evidence_id": f"e{evidence_id:04d}",
                "source_type": source_type,
                "layer_id": layer_id,
                "bbox": bbox_payload,
                "scale_type": scale_type,
                "answer": answer_result["answer"],
                "normalized_answer": normalize_answer_text(answer_result["normalized_answer"]),
                "avg_token_logprob": answer_result["avg_token_logprob"],
                "text_confidence": float(answer_result["text_confidence"]),
                "visual_confidence": float(visual_conf),
                "consistency_score": 0.0,
                "fallback_used": bool(answer_result["fallback_used"]),
                "answer_candidates": answer_result.get("answer_candidates", []),
                "generation_trace": answer_result.get("generation_trace", {}),
            }
        )
        evidence_id += 1

    append_evidence(
        source_type="original",
        answer_result=ori_result,
        layer_id=None,
        bbox_xyxy=None,
        scale_type=None,
        att_map=None,
    )

    if bool(int(getattr(args, "ds_reuse_primary_crop_evidence", 0))):
        append_evidence(
            source_type="same_layer_topk",
            answer_result=crop_result,
            layer_id=base_layer,
            bbox_xyxy=bbox,
            scale_type="tight",
            att_map=base_att_map,
        )

    same_layer_candidates = propose_topk_bboxes_from_att_map(
        att_map=base_att_map,
        image_size=image.size,
        bbox_size=bbox_size,
        top_k=max(1, args.ds_top_k),
        iou_dedup_threshold=args.ds_iou_dedup,
    )

    for cand in same_layer_candidates:
        cand_bbox = cand["bbox"]
        cand_result = _run_qwen_crop_answer(
            model=model,
            processor=processor,
            image=image,
            crop_bbox=cand_bbox,
            prompt=local_prompt,
            args=args,
        )
        append_evidence(
            source_type="same_layer_topk",
            answer_result=cand_result,
            layer_id=base_layer,
            bbox_xyxy=cand_bbox,
            scale_type="tight",
            att_map=base_att_map,
        )

    expansions = _parse_float_list(args.ds_bbox_expansions)
    if not expansions:
        expansions = [1.0, 1.2, 1.5]
    expansions = sorted(set([max(0.1, x) for x in expansions]))
    scale_names = _resolve_scale_names(expansions)

    for cand in same_layer_candidates:
        cand_bbox = cand["bbox"]
        for ratio, scale_name in zip(expansions, scale_names):
            if ratio <= 1.0 + 1e-6:
                continue
            scaled_bbox = expand_bbox(cand_bbox, image.size, ratio)
            scaled_result = _run_qwen_crop_answer(
                model=model,
                processor=processor,
                image=image,
                crop_bbox=scaled_bbox,
                prompt=local_prompt,
                args=args,
            )
            append_evidence(
                source_type="multi_scale",
                answer_result=scaled_result,
                layer_id=base_layer,
                bbox_xyxy=scaled_bbox,
                scale_type=scale_name,
                att_map=base_att_map,
            )

    for layer_id, layer_map in layer_to_att_map.items():
        if layer_id == base_layer:
            continue
        layer_bbox = bbox_from_att_image_adaptive(layer_map, image.size, bbox_size)
        layer_result = _run_qwen_crop_answer(
            model=model,
            processor=processor,
            image=image,
            crop_bbox=layer_bbox,
            prompt=local_prompt,
            args=args,
        )
        append_evidence(
            source_type="multi_layer",
            answer_result=layer_result,
            layer_id=layer_id,
            bbox_xyxy=layer_bbox,
            scale_type="tight",
            att_map=layer_map,
        )

    gradient_top_k = max(1, getattr(args, "ds_gradient_top_k", args.ds_top_k))
    grad_att_top_k = int(getattr(args, "ds_grad_att_top_k", 0) or 0)
    pure_grad_top_k = int(getattr(args, "ds_pure_grad_top_k", 0) or 0)
    if grad_att_top_k <= 0:
        grad_att_top_k = gradient_top_k
    if pure_grad_top_k <= 0:
        pure_grad_top_k = gradient_top_k
    gradient_expansions = _parse_float_list(getattr(args, "ds_gradient_bbox_expansions", ""))
    if not gradient_expansions:
        gradient_expansions = [1.0, 1.2]
    gradient_expansions = sorted(set([max(0.1, x) for x in gradient_expansions]))
    gradient_scale_names = _resolve_scale_names(gradient_expansions)
    gradient_proposal_mode = getattr(args, "ds_gradient_proposal_mode", "window")
    grad_att_proposal_mode = getattr(args, "ds_grad_att_proposal_mode", "") or gradient_proposal_mode
    pure_grad_proposal_mode = getattr(args, "ds_pure_grad_proposal_mode", "") or gradient_proposal_mode
    enable_grad_att = bool(int(getattr(args, "ds_enable_grad_att", 1)))
    enable_pure_grad = bool(int(getattr(args, "ds_enable_pure_grad", 1)))
    gradient_answer_prompt = (
        local_prompt
        if bool(int(getattr(args, "ds_gradient_use_local_prompt", 0)))
        else prompt
    )

    def append_gradient_family(source_type, att_map, layer_id):
        source_enabled = enable_grad_att if source_type == "grad_att" else enable_pure_grad
        if not source_enabled:
            return
        source_proposal_mode = grad_att_proposal_mode if source_type == "grad_att" else pure_grad_proposal_mode
        source_top_k = grad_att_top_k if source_type == "grad_att" else pure_grad_top_k
        if source_proposal_mode == "structured":
            if source_type == "grad_att":
                gradient_candidates = propose_peak_bboxes_from_map(
                    att_map=att_map,
                    image_size=image.size,
                    bbox_size=bbox_size,
                    top_k=source_top_k,
                    iou_dedup_threshold=args.ds_iou_dedup,
                    peak_window=args.ds_grad_peak_window,
                    peak_rel_threshold=args.ds_grad_peak_rel_threshold,
                )
            else:
                gradient_candidates = propose_component_bboxes_from_map(
                    att_map=att_map,
                    image_size=image.size,
                    bbox_size=bbox_size,
                    top_k=source_top_k,
                    iou_dedup_threshold=args.ds_iou_dedup,
                    threshold_percentile=args.ds_pure_grad_threshold_percentile,
                )
        else:
            gradient_candidates = propose_topk_bboxes_from_att_map(
                att_map=att_map,
                image_size=image.size,
                bbox_size=bbox_size,
                top_k=source_top_k,
                iou_dedup_threshold=args.ds_iou_dedup,
            )

        if not gradient_candidates:
            fallback_bbox = bbox_from_att_image_adaptive(att_map, image.size, bbox_size)
            gradient_candidates = [{"bbox": fallback_bbox, "score": 0.0, "ratio": 1.0}]

        for cand in gradient_candidates:
            base_bbox = cand["bbox"]
            for ratio, scale_name in zip(gradient_expansions, gradient_scale_names):
                scaled_bbox = base_bbox if abs(ratio - 1.0) <= 1e-6 else expand_bbox(base_bbox, image.size, ratio)
                answer_result = _run_qwen_crop_answer(
                    model=model,
                    processor=processor,
                    image=image,
                    crop_bbox=scaled_bbox,
                    prompt=gradient_answer_prompt,
                    args=args,
                )
                append_evidence(
                    source_type=source_type,
                    answer_result=answer_result,
                    layer_id=layer_id,
                    bbox_xyxy=scaled_bbox,
                    scale_type=scale_name,
                    att_map=att_map,
                )

    append_gradient_family(
        source_type="grad_att",
        att_map=grad_att_map,
        layer_id=base_layer,
    )
    append_gradient_family(
        source_type="pure_grad",
        att_map=pure_grad_map,
        layer_id=None,
    )

    normalized_answers = [item["normalized_answer"] for item in evidence_items]
    pairwise_consistency_matrix, consistency_scores = build_consistency(normalized_answers)
    for idx, score in enumerate(consistency_scores):
        evidence_items[idx]["consistency_score"] = float(score)

    family_candidate_distributions, global_candidate_distribution = _build_family_candidate_distributions(evidence_items)

    return {
        "original_answer": ori_result["answer"],
        "crop_answer": crop_result["answer"],
        "bbox": bbox,
        "num_img_tokens": int(crop_result["num_img_tokens"]),
        "original_answer_candidates": ori_result.get("answer_candidates", []),
        "crop_answer_candidates": crop_result.get("answer_candidates", []),
        "original_generation_trace": ori_result.get("generation_trace", {}),
        "crop_generation_trace": crop_result.get("generation_trace", {}),
        "evidences": evidence_items,
        "family_candidate_distributions": family_candidate_distributions,
        "global_candidate_distribution": global_candidate_distribution,
        "pairwise_consistency_matrix": pairwise_consistency_matrix,
        "candidate_answers": sorted({e['normalized_answer'] or '<empty>' for e in evidence_items}),
    }


def _run_llava_ds_multi_evidence(image, question, model, processor, bbox_size, args):
    return _run_non_qwen_ds_multi_evidence_impl(
        model_name="llava",
        image=image,
        question=question,
        model=model,
        processor=processor,
        bbox_size=bbox_size,
        args=args,
    )


def _run_non_qwen_ds_multi_evidence_impl(model_name, image, question, model, processor, bbox_size, args):
    if model_name not in {"llava", "llava_ov2", "blip", "internvl3"}:
        raise ValueError(f"Unsupported non-Qwen ds_multi_evidence model: {model_name}")
    return _run_ds_multi_evidence_impl(
        model_name=model_name,
        image=image,
        question=question,
        model=model,
        processor=processor,
        bbox_size=bbox_size,
        args=args,
    )


def _run_ds_multi_evidence_impl(model_name, image, question, model, processor, bbox_size, args):
    """
    Generate the LLaVA-1.5 evidence pool.
    """
    if model_name not in {'llava', 'llava_ov2', 'blip', 'internvl3'}:
        raise ValueError(f'Use the dedicated Qwen path for model: {model_name}')
    if bool(getattr(args, 'ds_yes_no_prompt', 0)):
        prompt = _build_short_answer_prompt(model_name, question, num_images=1, yes_no=True)
        if model_name == 'llava' and _resolve_llava_local_view_mode(args) == 'dualview':
            local_prompt = _build_llava_dual_view_prompt(question, yes_no=True)
        elif model_name == 'llava' and _resolve_llava_local_view_mode(args) == 'native_two_image':
            local_prompt = _build_llava_native_two_image_prompt(question, yes_no=True, style=getattr(args, 'llava_native_prompt_style', 'posthoc'))
        else:
            local_prompt = prompt
    else:
        use_docvqa_exact_prompt = bool(model_name == 'llava' and getattr(args, 'task', '') == 'docvqa' and int(getattr(args, 'llava_docvqa_exact_prompt', 0) or 0))
        if use_docvqa_exact_prompt:
            prompt = _build_llava_docvqa_exact_prompt(question)
        else:
            prompt = _build_short_answer_prompt(model_name, question, num_images=1)
        if model_name == 'llava' and _resolve_llava_local_view_mode(args) == 'dualview':
            if use_docvqa_exact_prompt:
                local_prompt = _build_llava_docvqa_exact_prompt(question, local_dualview=True)
            else:
                local_prompt = _build_llava_dual_view_prompt(question, strict_mode=bool(getattr(args, 'ds_strict_local_prompt', 0)))
        elif model_name == 'llava' and getattr(args, 'task', '') == 'docvqa' and (_resolve_llava_local_view_mode(args) == 'crop_dominant_concat'):
            local_prompt = _build_llava_docvqa_crop_dominant_prompt(question, strict_mode=bool(getattr(args, 'ds_strict_local_prompt', 0)))
        elif model_name == 'llava' and getattr(args, 'task', '') == 'docvqa' and (_resolve_llava_local_view_mode(args) == 'crop_main_inset'):
            local_prompt = _build_llava_docvqa_crop_main_inset_prompt(question, strict_mode=bool(getattr(args, 'ds_strict_local_prompt', 0)))
        elif model_name == 'llava' and _resolve_llava_local_view_mode(args) == 'native_two_image':
            if _use_llava_vstar_vicrop_compatible_dual(model_name, args):
                local_prompt = _build_llava_vstar_inputopt_prompt(question, args)
            elif _use_llava_docvqa_vstar_prompt_dual(model_name, args):
                local_prompt = _build_llava_vstar_inputopt_prompt(question, args)
            else:
                local_prompt = _build_llava_native_two_image_prompt(question, strict_mode=bool(getattr(args, 'ds_strict_local_prompt', 0)), style=getattr(args, 'llava_native_prompt_style', 'posthoc'))
        else:
            local_num_images = 1
            if model_name != 'llava' or _resolve_llava_local_view_mode(args) == 'native_two_image':
                local_num_images = 2
            local_prompt = _build_short_answer_prompt(model_name, question, num_images=local_num_images, strict_mode=bool(getattr(args, 'ds_strict_local_prompt', 0)))
    attention_prompt = prompt
    if _use_llava_vstar_vicrop_compatible_dual(model_name, args) or _use_llava_docvqa_vstar_prompt_dual(model_name, args):
        attention_prompt = _build_llava_vicrop_single_image_prompt(question)
    general_question = 'Write a general description of the image.'
    if _use_llava_vstar_vicrop_compatible_dual(model_name, args) or _use_llava_docvqa_vstar_prompt_dual(model_name, args):
        general_prompt = _build_llava_vicrop_single_image_prompt(general_question)
    else:
        general_prompt = _build_short_answer_prompt(model_name, general_question, num_images=1)
    requested_layers = _parse_int_list(args.ds_layers)
    layer_to_att_map, base_layer, grad_att_map, pure_grad_map = _compute_ds_attention_maps(model_name=model_name, image=image, prompt=attention_prompt, general_prompt=general_prompt, model=model, processor=processor, requested_layers=requested_layers, args=args)
    resolved_layers = list(layer_to_att_map.keys())
    if base_layer not in layer_to_att_map:
        base_layer = resolved_layers[0]
    base_att_map = layer_to_att_map[base_layer]
    bbox = bbox_from_att_image_adaptive(base_att_map, image.size, bbox_size)
    crop_image = image.crop(bbox)
    local_images = _build_local_view_inputs(model_name, image, crop_image, args)
    ori_result = _generate_standard_answer_with_confidence(model_name=model_name, model=model, processor=processor, images=[image], prompt=prompt, max_new_tokens=args.ds_max_new_tokens, candidate_topk=1 if _use_llava_vstar_vicrop_compatible_dual(model_name, args) else args.ds_answer_topk, trace_topk=args.ds_trace_topk, trace_steps=args.ds_trace_steps, include_generation_trace=bool(args.ds_include_generation_trace), enable_clean_filter=bool(getattr(args, 'ds_enable_original_clean_filter', 0)), enable_quality_rerank=bool(getattr(args, 'ds_enable_answer_quality_rerank', 0)))
    if _use_llava_vstar_vicrop_compatible_dual(model_name, args):
        original_greedy_candidates = [dict(candidate) for candidate in ori_result.get('answer_candidates', [])]
        original_option_candidates = _score_llava_vstar_option_candidates(model=model, processor=processor, images=[image], prompt=prompt, candidate_topk=args.ds_answer_topk, required_answer=ori_result.get('normalized_answer', ori_result.get('answer', '')))
        if original_option_candidates:
            ori_result['answer_candidates'] = original_option_candidates
        original_trace = ori_result.setdefault('generation_trace', {})
        original_trace['greedy_candidate_before_option_scoring'] = original_greedy_candidates
        original_trace['beam_candidates_preserved'] = False
        original_trace['beam_answer_candidates'] = []
        original_trace['candidate_distribution_type'] = 'vstar_exact_option_first_token'
    if _use_llava_vstar_vicrop_compatible_dual(model_name, args):
        crop_result = _generate_llava_vicrop_compatible_dual_answer_with_confidence(model=model, processor=processor, images=local_images, prompt=local_prompt, max_new_tokens=_resolve_local_max_new_tokens(args), candidate_topk=_resolve_local_answer_topk(args), trace_topk=args.ds_trace_topk, trace_steps=args.ds_trace_steps, include_generation_trace=bool(args.ds_include_generation_trace))
    else:
        crop_result = _generate_standard_answer_with_confidence(model_name=model_name, model=model, processor=processor, images=local_images, prompt=local_prompt, max_new_tokens=_resolve_local_max_new_tokens(args), candidate_topk=_resolve_local_answer_topk(args), trace_topk=args.ds_trace_topk, trace_steps=args.ds_trace_steps, include_generation_trace=bool(args.ds_include_generation_trace), enable_clean_filter=bool(getattr(args, 'ds_enable_local_clean_filter', 0)), enable_quality_rerank=bool(getattr(args, 'ds_enable_answer_quality_rerank', 0)))
    evidence_items = []
    max_evidences = max(1, args.ds_max_evidences)
    evidence_id = 0

    def append_evidence(source_type, answer_result, layer_id=None, bbox_xyxy=None, scale_type=None, att_map=None):
        nonlocal evidence_id
        if len(evidence_items) >= max_evidences:
            return
        if bbox_xyxy is None:
            visual_conf = 0.5
            bbox_payload = None
        else:
            bbox_xyxy = clamp_bbox(bbox_xyxy, image.size)
            bbox_payload = bbox_xyxy
            visual_conf = attention_mass_in_bbox(att_map=att_map, bbox=bbox_xyxy, image_size=image.size)
        answer_candidates = answer_result.get('answer_candidates', [])
        candidate_temperature = 1.0
        if model_name == 'llava' and getattr(args, 'task', '') == 'vstar':
            candidate_temperature = _llava_vstar_candidate_temperature(args, source_type)
            answer_candidates = _calibrate_llava_vstar_candidate_temperature(answer_candidates, candidate_temperature)
        evidence_items.append({
            'evidence_id': f'e{evidence_id:04d}', 'source_type': source_type,
            'layer_id': layer_id, 'bbox': bbox_payload, 'scale_type': scale_type,
            'answer': answer_result['answer'],
            'normalized_answer': normalize_answer_text(answer_result['normalized_answer']),
            'avg_token_logprob': answer_result['avg_token_logprob'],
            'text_confidence': float(answer_result['text_confidence']),
            'visual_confidence': float(visual_conf), 'consistency_score': 0.0,
            'fallback_used': bool(answer_result['fallback_used']),
            'answer_candidates': answer_candidates,
            'candidate_temperature': float(candidate_temperature),
            'generation_trace': answer_result.get('generation_trace', {}),
        })
        evidence_id += 1
    append_evidence(source_type='original', answer_result=ori_result, layer_id=None, bbox_xyxy=None, scale_type=None, att_map=None)
    use_adaptive_primary_evidence = bool(_use_llava_vstar_vicrop_compatible_dual(model_name, args) or (model_name == 'llava' and getattr(args, 'task', '') == 'docvqa' and int(getattr(args, 'llava_docvqa_adaptive_evidence', 0) or 0)))
    if use_adaptive_primary_evidence:
        append_evidence(source_type='same_layer_adaptive', answer_result=crop_result, layer_id=base_layer, bbox_xyxy=bbox, scale_type='adaptive', att_map=base_att_map)
    same_layer_candidates = propose_topk_bboxes_from_att_map(att_map=base_att_map, image_size=image.size, bbox_size=bbox_size, top_k=max(1, args.ds_top_k), iou_dedup_threshold=args.ds_iou_dedup)
    for cand in same_layer_candidates:
        cand_bbox = cand['bbox']
        cand_result = _run_ds_crop_answer(model_name=model_name, model=model, processor=processor, image=image, crop_bbox=cand_bbox, prompt=local_prompt, args=args)
        append_evidence(source_type='same_layer_topk', answer_result=cand_result, layer_id=base_layer, bbox_xyxy=cand_bbox, scale_type='tight', att_map=base_att_map)
    expansions = _parse_float_list(args.ds_bbox_expansions)
    if not expansions:
        expansions = [1.0, 1.2, 1.5]
    expansions = sorted(set([max(0.1, x) for x in expansions]))
    scale_names = _resolve_scale_names(expansions)
    for cand in same_layer_candidates:
        cand_bbox = cand['bbox']
        for ratio, scale_name in zip(expansions, scale_names):
            if ratio <= 1.0 + 1e-06:
                continue
            scaled_bbox = expand_bbox(cand_bbox, image.size, ratio)
            scaled_result = _run_ds_crop_answer(model_name=model_name, model=model, processor=processor, image=image, crop_bbox=scaled_bbox, prompt=local_prompt, args=args)
            append_evidence(source_type='multi_scale', answer_result=scaled_result, layer_id=base_layer, bbox_xyxy=scaled_bbox, scale_type=scale_name, att_map=base_att_map)
    for layer_id, layer_map in layer_to_att_map.items():
        if layer_id == base_layer:
            continue
        layer_bbox = bbox_from_att_image_adaptive(layer_map, image.size, bbox_size)
        layer_result = _run_ds_crop_answer(model_name=model_name, model=model, processor=processor, image=image, crop_bbox=layer_bbox, prompt=local_prompt, args=args)
        append_evidence(source_type='multi_layer', answer_result=layer_result, layer_id=layer_id, bbox_xyxy=layer_bbox, scale_type='tight', att_map=layer_map)
    gradient_top_k = max(1, getattr(args, 'ds_gradient_top_k', args.ds_top_k))
    grad_att_top_k = int(getattr(args, 'ds_grad_att_top_k', 0) or 0)
    pure_grad_top_k = int(getattr(args, 'ds_pure_grad_top_k', 0) or 0)
    if grad_att_top_k <= 0:
        grad_att_top_k = gradient_top_k
    if pure_grad_top_k <= 0:
        pure_grad_top_k = gradient_top_k
    gradient_expansions = _parse_float_list(getattr(args, 'ds_gradient_bbox_expansions', ''))
    if not gradient_expansions:
        gradient_expansions = [1.0, 1.2]
    gradient_expansions = sorted(set([max(0.1, x) for x in gradient_expansions]))
    gradient_scale_names = _resolve_scale_names(gradient_expansions)
    gradient_proposal_mode = getattr(args, 'ds_gradient_proposal_mode', 'window')
    grad_att_proposal_mode = getattr(args, 'ds_grad_att_proposal_mode', '') or gradient_proposal_mode
    pure_grad_proposal_mode = getattr(args, 'ds_pure_grad_proposal_mode', '') or gradient_proposal_mode
    enable_grad_att = bool(int(getattr(args, 'ds_enable_grad_att', 1)))
    enable_pure_grad = bool(int(getattr(args, 'ds_enable_pure_grad', 1)))
    gradient_answer_prompt = local_prompt if bool(int(getattr(args, 'ds_gradient_use_local_prompt', 0))) else prompt

    def append_gradient_family(source_type, att_map, layer_id):
        source_enabled = enable_grad_att if source_type == 'grad_att' else enable_pure_grad
        if not source_enabled:
            return
        source_proposal_mode = grad_att_proposal_mode if source_type == 'grad_att' else pure_grad_proposal_mode
        source_top_k = grad_att_top_k if source_type == 'grad_att' else pure_grad_top_k
        if source_proposal_mode == 'structured':
            if source_type == 'grad_att':
                gradient_candidates = propose_peak_bboxes_from_map(att_map=att_map, image_size=image.size, bbox_size=bbox_size, top_k=source_top_k, iou_dedup_threshold=args.ds_iou_dedup, peak_window=args.ds_grad_peak_window, peak_rel_threshold=args.ds_grad_peak_rel_threshold)
            else:
                gradient_candidates = propose_component_bboxes_from_map(att_map=att_map, image_size=image.size, bbox_size=bbox_size, top_k=source_top_k, iou_dedup_threshold=args.ds_iou_dedup, threshold_percentile=args.ds_pure_grad_threshold_percentile)
        else:
            gradient_candidates = propose_topk_bboxes_from_att_map(att_map=att_map, image_size=image.size, bbox_size=bbox_size, top_k=source_top_k, iou_dedup_threshold=args.ds_iou_dedup)
        if not gradient_candidates:
            fallback_bbox = bbox_from_att_image_adaptive(att_map, image.size, bbox_size)
            gradient_candidates = [{'bbox': fallback_bbox, 'score': 0.0, 'ratio': 1.0}]
        for cand in gradient_candidates:
            base_bbox = cand['bbox']
            for ratio, scale_name in zip(gradient_expansions, gradient_scale_names):
                scaled_bbox = base_bbox if abs(ratio - 1.0) <= 1e-06 else expand_bbox(base_bbox, image.size, ratio)
                source_specific_mode = int(getattr(args, 'llava_vstar_grad_att_crop_only' if source_type == 'grad_att' else 'llava_vstar_pure_grad_crop_only', -1))
                if source_specific_mode < 0:
                    source_specific_mode = int(getattr(args, 'llava_vstar_gradient_crop_only', 0) or 0)
                use_gradient_crop_only = bool(model_name == 'llava' and getattr(args, 'task', '') == 'vstar' and source_specific_mode)
                if use_gradient_crop_only:
                    gradient_crop_prompt = _build_short_answer_prompt('llava', question, num_images=1, strict_mode=bool(getattr(args, 'ds_strict_local_prompt', 0)))
                    answer_result = _run_llava_vstar_gradient_crop_only_answer(model=model, processor=processor, image=image, crop_bbox=scaled_bbox, prompt=gradient_crop_prompt, args=args)
                else:
                    answer_result = _run_ds_crop_answer(model_name=model_name, model=model, processor=processor, image=image, crop_bbox=scaled_bbox, prompt=gradient_answer_prompt, args=args)
                append_evidence(source_type=source_type, answer_result=answer_result, layer_id=layer_id, bbox_xyxy=scaled_bbox, scale_type=scale_name, att_map=att_map)
    append_gradient_family(source_type='grad_att', att_map=grad_att_map, layer_id=base_layer)
    append_gradient_family(source_type='pure_grad', att_map=pure_grad_map, layer_id=None)
    normalized_answers = [item['normalized_answer'] for item in evidence_items]
    pairwise_consistency_matrix, consistency_scores = build_consistency(normalized_answers)
    for idx, score in enumerate(consistency_scores):
        evidence_items[idx]['consistency_score'] = float(score)
    family_candidate_distributions, global_candidate_distribution = _build_family_candidate_distributions(evidence_items)
    return {
        'original_answer': ori_result['answer'],
        'crop_answer': crop_result['answer'],
        'bbox': bbox,
        'num_img_tokens': int(crop_result['num_img_tokens']),
        'original_answer_candidates': ori_result.get('answer_candidates', []),
        'crop_answer_candidates': crop_result.get('answer_candidates', []),
        'original_generation_trace': ori_result.get('generation_trace', {}),
        'crop_generation_trace': crop_result.get('generation_trace', {}),
        'evidences': evidence_items,
        'family_candidate_distributions': family_candidate_distributions,
        'global_candidate_distribution': global_candidate_distribution,
        'pairwise_consistency_matrix': pairwise_consistency_matrix,
        'candidate_answers': sorted({e['normalized_answer'] or '<empty>' for e in evidence_items}),
    }


DEFAULTS = {
    'ds_answer_topk': 3,
    'ds_bbox_expansions': '1.0,1.2,1.5',
    'ds_enable_answer_quality_rerank': 0,
    'ds_enable_grad_att': 1,
    'ds_enable_local_clean_filter': 0,
    'ds_enable_original_clean_filter': 0,
    'ds_enable_pure_grad': 1,
    'ds_grad_att_proposal_mode': '',
    'ds_grad_att_top_k': 0,
    'ds_grad_peak_rel_threshold': 0.2,
    'ds_grad_peak_window': 3,
    'ds_gradient_bbox_expansions': '1.0,1.2',
    'ds_gradient_proposal_mode': 'window',
    'ds_gradient_top_k': 3,
    'ds_gradient_use_local_prompt': 0,
    'ds_include_generation_trace': 1,
    'ds_iou_dedup': 0.6,
    'ds_layers': '',
    'ds_local_answer_topk': 0,
    'ds_local_max_new_tokens': 0,
    'ds_max_evidences': 24,
    'ds_max_new_tokens': 20,
    'ds_pure_grad_proposal_mode': '',
    'ds_pure_grad_threshold_percentile': 85.0,
    'ds_pure_grad_top_k': 0,
    'ds_reuse_primary_crop_evidence': 0,
    'ds_strict_local_prompt': 0,
    'ds_top_k': 3,
    'ds_trace_steps': 5,
    'ds_trace_topk': 5,
    'ds_yes_no_prompt': 0,
    'llava_docvqa_adaptive_evidence': 0,
    'llava_docvqa_exact_prompt': 0,
    'llava_docvqa_highres_relatt': 0,
    'llava_docvqa_vstar_prompt_dual': 0,
    'llava_local_view_mode': 'dualview',
    'llava_native_prompt_style': 'posthoc',
    'llava_vstar_attention_candidate_temperature': 1.0,
    'llava_vstar_crop_preprocess': 'none',
    'llava_vstar_grad_att_crop_only': -1,
    'llava_vstar_gradient_candidate_temperature': 1.0,
    'llava_vstar_gradient_crop_only': 0,
    'llava_vstar_highres_relatt': 0,
    'llava_vstar_input_variant': 'full_crop',
    'llava_vstar_original_candidate_temperature': 1.0,
    'llava_vstar_vicrop_compatible_dual': 0,
    'qwen25_attention_device': '',
    'qwen25_max_pixels': 256 * 28 * 28,
    'task': 'textvqa',
}
