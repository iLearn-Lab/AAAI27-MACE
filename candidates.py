"""Deterministic Qwen decoding, candidate probabilities and generation traces."""
import re

import numpy as np
import torch

from sdea import normalize_answer_text
from views import prepare_qwen2_5_input


QWEN_IMAGE_TOKEN_ID = 151655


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

    best_candidate = cleaned_candidates[0]
    final_answer = best_candidate.get("answer", "")
    final_normalized = best_candidate.get("normalized_answer", "")
    return cleaned_candidates, final_answer, final_normalized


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
