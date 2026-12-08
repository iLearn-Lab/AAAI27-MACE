"""Structured Dirichlet evidence aggregation (historical v3.2)."""

import math
import re
from copy import deepcopy
from .evidence import bbox_iou, evidence_strength, normalize_answer_text


FAMILY_ORDER = [
    "original",
    "same_layer_topk",
    "multi_scale",
    "multi_layer",
    "grad_att",
    "pure_grad",
]


def normalize_answer(text):
    normalized = normalize_answer_text(text)
    return normalized if normalized else "<empty>"


def compute_evidence_reliability(evidence, alpha, beta, gamma):
    return float(
        evidence_strength(
            evidence.get("text_confidence", 0.0),
            evidence.get("visual_confidence", 0.0),
            evidence.get("consistency_score", 0.0),
            alpha,
            beta,
            gamma,
        )
    )


def collect_candidate_answers(item):
    seen = set()
    answers = []

    for answer in item.get("candidate_answers", []):
        normalized = normalize_answer(answer)
        if normalized not in seen:
            seen.add(normalized)
            answers.append(normalized)

    for family_name in FAMILY_ORDER:
        family_distribution = item.get("family_candidate_distributions", {}).get(family_name, {})
        for answer in family_distribution.keys():
            normalized = normalize_answer(answer)
            if normalized not in seen:
                seen.add(normalized)
                answers.append(normalized)

    for evidence in item.get("evidences", []):
        normalized = normalize_answer(evidence.get("normalized_answer", ""))
        if normalized not in seen:
            seen.add(normalized)
            answers.append(normalized)

        for candidate in evidence.get("answer_candidates", []):
            normalized = normalize_answer(candidate.get("normalized_answer", candidate.get("answer", "")))
            if normalized not in seen:
                seen.add(normalized)
                answers.append(normalized)

    if not answers:
        answers = ["<empty>"]
    return answers


def normalize_candidate_probs(candidates):
    prob_sum = 0.0
    normalized_items = []

    for candidate in candidates:
        normalized_answer = normalize_answer(
            candidate.get("normalized_answer", candidate.get("answer", ""))
        )
        prob = max(0.0, float(candidate.get("candidate_prob", 0.0)))
        normalized_items.append((normalized_answer, prob))
        prob_sum += prob

    if prob_sum <= 1e-8:
        fallback = []
        seen = set()
        for normalized_answer, _ in normalized_items:
            if normalized_answer in seen:
                continue
            seen.add(normalized_answer)
            fallback.append((normalized_answer, 1.0))
        if not fallback:
            fallback = [("<empty>", 1.0)]
        prob_sum = float(len(fallback))
        return [(answer, prob / prob_sum) for answer, prob in fallback]

    return [(answer, prob / prob_sum) for answer, prob in normalized_items]


def clamp01(value):
    return float(max(0.0, min(1.0, float(value))))


def summarize_generation_confidence(evidence, token_weight, step_weight):
    """
    Summarize token-level and step-level generation certainty into [0,1].
    """

    trace = evidence.get("generation_trace") or {}
    token_logprobs = trace.get("token_logprobs") or []
    step_top_tokens = trace.get("step_top_tokens") or []

    token_conf = None
    if token_logprobs:
        token_probs = [
            float(math.exp(max(min(float(logprob), 0.0), -20.0)))
            for logprob in token_logprobs
        ]
        token_conf = clamp01(sum(token_probs) / len(token_probs))

    step_conf = None
    if step_top_tokens:
        margins = []
        for step_item in step_top_tokens:
            top_tokens = step_item.get("top_tokens") or []
            if not top_tokens:
                continue
            p1 = float(max(0.0, top_tokens[0].get("prob", 0.0)))
            if len(top_tokens) >= 2:
                p2 = float(max(0.0, top_tokens[1].get("prob", 0.0)))
                margin = p1 - p2
            else:
                margin = p1
            margins.append(clamp01(margin))
        if margins:
            step_conf = clamp01(sum(margins) / len(margins))

    available = []
    weight_sum = 0.0
    if token_conf is not None and token_weight > 0:
        available.append((token_conf, float(token_weight)))
        weight_sum += float(token_weight)
    if step_conf is not None and step_weight > 0:
        available.append((step_conf, float(step_weight)))
        weight_sum += float(step_weight)

    if weight_sum <= 1e-8:
        return {
            "token_confidence": None,
            "step_confidence": None,
            "generation_confidence": 1.0,
        }

    generation_confidence = sum(value * weight for value, weight in available) / weight_sum
    return {
        "token_confidence": token_conf,
        "step_confidence": step_conf,
        "generation_confidence": clamp01(generation_confidence),
    }


def compute_effective_reliability(
    evidence,
    alpha,
    beta,
    gamma,
    token_weight,
    step_weight,
    generation_blend,
):
    """
    Blend base evidence reliability with generation certainty summaries.
    """

    base_reliability = float(
        compute_evidence_reliability(
            evidence=evidence,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    )
    generation_summary = summarize_generation_confidence(
        evidence=evidence,
        token_weight=token_weight,
        step_weight=step_weight,
    )
    generation_confidence = float(generation_summary["generation_confidence"])
    generation_gate = float((1.0 - generation_blend) + generation_blend * generation_confidence)
    effective_reliability = float(base_reliability * generation_gate)

    return {
        "base_reliability": base_reliability,
        "token_confidence": generation_summary["token_confidence"],
        "step_confidence": generation_summary["step_confidence"],
        "generation_confidence": generation_confidence,
        "generation_gate": generation_gate,
        "effective_reliability": effective_reliability,
    }


GROUP_ORDER = ["original", "attention_local", "gradient_local"]


SOURCE_TO_GROUP = {
    "original": "original",
    "same_layer_topk": "attention_local",
    "multi_scale": "attention_local",
    "multi_layer": "attention_local",
    "grad_att": "gradient_local",
    "pure_grad": "gradient_local",
}


def normalized_entropy(prob_map):
    probs = [float(v) for v in prob_map.values() if float(v) > 1e-12]
    if len(prob_map) <= 1 or not probs:
        return 0.0
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    max_entropy = math.log(max(len(prob_map), 2))
    return float(entropy / max(max_entropy, 1e-12))


def build_group_supports_v3_1(
    item,
    candidate_answers,
    alpha,
    beta,
    gamma,
    token_weight,
    step_weight,
    generation_blend,
):
    answer_set = set(candidate_answers)
    group_raw_support = {group: {answer: 0.0 for answer in candidate_answers} for group in GROUP_ORDER}
    group_total_support = {group: 0.0 for group in GROUP_ORDER}
    group_soft_trace = {group: [] for group in GROUP_ORDER}

    for evidence in item.get("evidences", []):
        group_name = SOURCE_TO_GROUP.get(evidence.get("source_type"), "attention_local")
        reliability_info = compute_effective_reliability(
            evidence=evidence,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            token_weight=token_weight,
            step_weight=step_weight,
            generation_blend=generation_blend,
        )

        evidence["dirichlet_rich_v3_1_base_reliability"] = float(reliability_info["base_reliability"])
        evidence["dirichlet_rich_v3_1_generation_confidence"] = float(
            reliability_info["generation_confidence"]
        )
        evidence["dirichlet_rich_v3_1_generation_gate"] = float(reliability_info["generation_gate"])
        evidence["dirichlet_rich_v3_1_effective_reliability"] = float(
            reliability_info["effective_reliability"]
        )
        evidence["dirichlet_rich_v3_1_group"] = group_name

        candidates = evidence.get("answer_candidates") or []
        normalized_candidates = normalize_candidate_probs(candidates)

        candidate_map = {}
        evidence_trace = {
            "source_type": evidence.get("source_type"),
            "normalized_answer": evidence.get("normalized_answer", "") or "<empty>",
            "bbox": evidence.get("bbox"),
            "base_reliability": float(reliability_info["base_reliability"]),
            "token_confidence": reliability_info["token_confidence"],
            "step_confidence": reliability_info["step_confidence"],
            "generation_confidence": float(reliability_info["generation_confidence"]),
            "generation_gate": float(reliability_info["generation_gate"]),
            "effective_reliability": float(reliability_info["effective_reliability"]),
            "candidate_supports": [],
        }

        for answer, prob in normalized_candidates:
            if answer not in answer_set:
                continue
            soft_support = float(reliability_info["effective_reliability"] * prob)
            group_raw_support[group_name][answer] += soft_support
            candidate_map[answer] = float(prob)
            evidence_trace["candidate_supports"].append(
                {
                    "answer": answer,
                    "candidate_prob": float(prob),
                    "soft_support": soft_support,
                }
            )

        evidence_trace["candidate_prob_map"] = candidate_map
        group_soft_trace[group_name].append(evidence_trace)

    for group_name in GROUP_ORDER:
        group_total_support[group_name] = float(sum(group_raw_support[group_name].values()))

    return group_raw_support, group_total_support, group_soft_trace


def candidate_distribution_similarity(candidate_map_a, candidate_map_b):
    keys = set(candidate_map_a.keys()) | set(candidate_map_b.keys())
    if not keys:
        return 0.0
    dot = sum(float(candidate_map_a.get(k, 0.0)) * float(candidate_map_b.get(k, 0.0)) for k in keys)
    norm_a = math.sqrt(sum(float(candidate_map_a.get(k, 0.0)) ** 2 for k in keys))
    norm_b = math.sqrt(sum(float(candidate_map_b.get(k, 0.0)) ** 2 for k in keys))
    if norm_a <= 1e-8 or norm_b <= 1e-8:
        return 0.0
    return float(dot / (norm_a * norm_b))


def estimate_group_redundancy(group_trace):
    if len(group_trace) <= 1:
        return 0.0

    pair_scores = []
    for i in range(len(group_trace)):
        for j in range(i + 1, len(group_trace)):
            trace_a = group_trace[i]
            trace_b = group_trace[j]

            candidate_sim = candidate_distribution_similarity(
                trace_a.get("candidate_prob_map", {}),
                trace_b.get("candidate_prob_map", {}),
            )

            bbox_a = trace_a.get("bbox")
            bbox_b = trace_b.get("bbox")
            bbox_sim = 0.0
            if bbox_a and bbox_b:
                bbox_sim = float(bbox_iou(bbox_a, bbox_b))

            pair_scores.append(float(0.5 * candidate_sim + 0.5 * bbox_sim))

    if not pair_scores:
        return 0.0
    return float(sum(pair_scores) / len(pair_scores))


def compute_group_discount_components(
    group_name,
    support_map,
    total_support,
    group_trace,
    tau,
    sharpness_scale,
    generation_scale,
    redundancy_scale,
):
    alpha_group = {answer: 1.0 + float(support_map.get(answer, 0.0)) for answer in support_map.keys()}
    alpha_sum = float(sum(alpha_group.values()))

    if alpha_sum <= 1e-8:
        posterior = {answer: 1.0 / max(len(alpha_group), 1) for answer in alpha_group.keys()}
    else:
        posterior = {answer: float(alpha_group[answer] / alpha_sum) for answer in alpha_group.keys()}

    sharpness = float(1.0 - normalized_entropy(posterior))
    avg_generation_confidence = 1.0
    if group_trace:
        avg_generation_confidence = float(
            sum(float(t.get("generation_confidence", 1.0)) for t in group_trace) / len(group_trace)
        )

    redundancy = float(estimate_group_redundancy(group_trace))

    support_term = float(total_support / (total_support + max(1e-8, tau)))
    sharpness_term = float((1.0 - sharpness_scale) + sharpness_scale * sharpness)
    generation_term = float((1.0 - generation_scale) + generation_scale * avg_generation_confidence)
    redundancy_term = float((1.0 - redundancy_scale) + redundancy_scale * (1.0 - redundancy))

    discount_lambda = float(clamp01(support_term * sharpness_term * generation_term * redundancy_term))

    return {
        "group_name": group_name,
        "posterior": posterior,
        "sharpness": sharpness,
        "generation_confidence": avg_generation_confidence,
        "redundancy": redundancy,
        "support_term": support_term,
        "sharpness_term": sharpness_term,
        "generation_term": generation_term,
        "redundancy_term": redundancy_term,
        "discount_lambda": discount_lambda,
    }


def fuse_dirichlet_v3_1(
    candidate_answers,
    group_raw_support,
    group_total_support,
    group_soft_trace,
    tau,
    group_weights,
    sharpness_scale,
    generation_scale,
    redundancy_scale,
):
    group_discount_lambda = {}
    group_sharpness = {}
    group_generation_confidence = {}
    group_redundancy = {}
    group_discount_components = {}
    group_posteriors = {}
    dirichlet_alpha_fused = {answer: 1.0 for answer in candidate_answers}

    for group_name in GROUP_ORDER:
        support_map = group_raw_support.get(group_name, {})
        components = compute_group_discount_components(
            group_name=group_name,
            support_map=support_map,
            total_support=group_total_support.get(group_name, 0.0),
            group_trace=group_soft_trace.get(group_name, []),
            tau=tau,
            sharpness_scale=sharpness_scale,
            generation_scale=generation_scale,
            redundancy_scale=redundancy_scale,
        )

        group_discount_lambda[group_name] = float(components["discount_lambda"])
        group_sharpness[group_name] = float(components["sharpness"])
        group_generation_confidence[group_name] = float(components["generation_confidence"])
        group_redundancy[group_name] = float(components["redundancy"])
        group_posteriors[group_name] = components["posterior"]
        group_discount_components[group_name] = {
            "support_term": float(components["support_term"]),
            "sharpness_term": float(components["sharpness_term"]),
            "generation_term": float(components["generation_term"]),
            "redundancy_term": float(components["redundancy_term"]),
        }

        weight = float(group_weights.get(group_name, 1.0))
        for answer in candidate_answers:
            dirichlet_alpha_fused[answer] += float(
                weight * components["discount_lambda"] * support_map.get(answer, 0.0)
            )

    alpha_sum = float(sum(dirichlet_alpha_fused.values()))
    if alpha_sum <= 1e-8:
        dirichlet_probs = {answer: 1.0 / max(len(candidate_answers), 1) for answer in candidate_answers}
    else:
        dirichlet_probs = {
            answer: float(dirichlet_alpha_fused[answer] / alpha_sum)
            for answer in candidate_answers
        }

    sorted_probs = sorted(dirichlet_probs.items(), key=lambda x: x[1], reverse=True)
    final_answer = sorted_probs[0][0] if sorted_probs else ""
    top1 = float(sorted_probs[0][1]) if sorted_probs else 0.0
    top2 = float(sorted_probs[1][1]) if len(sorted_probs) > 1 else 0.0

    dirichlet_total_evidence = float(sum(max(v - 1.0, 0.0) for v in dirichlet_alpha_fused.values()))
    k = max(len(candidate_answers), 1)
    dirichlet_uncertainty = float(k / max(alpha_sum, 1e-8))

    return {
        "group_discount_lambda_rich_v3_1": {k: float(v) for k, v in group_discount_lambda.items()},
        "group_sharpness_rich_v3_1": {k: float(v) for k, v in group_sharpness.items()},
        "group_generation_confidence_rich_v3_1": {
            k: float(v) for k, v in group_generation_confidence.items()
        },
        "group_redundancy_rich_v3_1": {k: float(v) for k, v in group_redundancy.items()},
        "group_discount_components_rich_v3_1": group_discount_components,
        "group_posteriors_rich_v3_1": group_posteriors,
        "dirichlet_alpha_fused_rich_v3_1": {k: float(v) for k, v in dirichlet_alpha_fused.items()},
        "dirichlet_probs_rich_v3_1": {k: float(v) for k, v in dirichlet_probs.items()},
        "dirichlet_total_evidence_rich_v3_1": dirichlet_total_evidence,
        "dirichlet_uncertainty_rich_v3_1": float(dirichlet_uncertainty),
        "dirichlet_margin_rich_v3_1": float(top1 - top2),
        "final_answer_dirichlet_rich_v3_1": final_answer,
    }


def parse_mcq_options(question):
    options = {}
    for line in str(question).splitlines():
        match = re.match(r"^\s*\(([A-Da-d])\)\s*(.*?)\s*$", line)
        if match:
            options[match.group(1).lower()] = normalize_mcq_text(match.group(2))
    return options


def normalize_mcq_text(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def normalize_vstar_candidate(answer, question):
    text = str(answer).strip()
    letter_match = re.match(r"^\s*\(?([A-Da-d])\)?\s*(?:[\).:]|$)", text)
    if letter_match:
        return letter_match.group(1).lower()

    options = parse_mcq_options(question)
    normalized_text = normalize_mcq_text(text)
    for letter, option_text in options.items():
        if normalized_text == option_text:
            return letter
    for letter, option_text in options.items():
        if option_text and (option_text in normalized_text or normalized_text in option_text):
            return letter

    return normalized_text if normalized_text else "<empty>"


def normalize_trace_answer_fields(item, task):
    if task != "vstar":
        return item

    def normalize_candidate(answer):
        return normalize_vstar_candidate(answer, item.get("question", ""))

    answer_fields = [
        "original_answer",
        "crop_answer",
        "final_answer_ds",
        "final_answer_vote",
        "final_answer_max_text",
        "final_answer_max_visual",
        "final_answer_max_combined",
    ]
    for field in answer_fields:
        if field in item:
            item[field] = normalize_candidate(item.get(field, ""))

    item["candidate_answers"] = [
        normalize_candidate(answer)
        for answer in item.get("candidate_answers", [])
    ]

    normalized_family_distributions = {}
    for family, distribution in item.get("family_candidate_distributions", {}).items():
        merged = {}
        for answer, value in distribution.items():
            normalized = normalize_candidate(answer)
            merged[normalized] = float(merged.get(normalized, 0.0)) + float(value)
        normalized_family_distributions[family] = merged
    if normalized_family_distributions:
        item["family_candidate_distributions"] = normalized_family_distributions

    for evidence in item.get("evidences", []):
        normalized_answer = normalize_candidate(evidence.get("normalized_answer", evidence.get("answer", "")))
        evidence["normalized_answer"] = normalized_answer
        evidence["answer"] = normalized_answer
        for candidate in evidence.get("answer_candidates", []):
            candidate_normalized = normalize_candidate(candidate.get("normalized_answer", candidate.get("answer", "")))
            candidate["normalized_answer"] = candidate_normalized
            candidate["answer"] = candidate_normalized

    return item


def compute_trace_priority(trace):
    candidate_supports = trace.get("candidate_supports", [])
    if not candidate_supports:
        return float(trace.get("effective_reliability", 0.0))
    top_prob = max(float(item.get("candidate_prob", 0.0)) for item in candidate_supports)
    return float(trace.get("effective_reliability", 0.0) * top_prob)


def is_redundant_trace(trace, selected_trace, bbox_iou_threshold, candidate_similarity_threshold):
    bbox_a = trace.get("bbox")
    bbox_b = selected_trace.get("bbox")
    bbox_overlap = 0.0
    if bbox_a and bbox_b:
        bbox_overlap = float(bbox_iou(bbox_a, bbox_b))

    candidate_sim = candidate_distribution_similarity(
        trace.get("candidate_prob_map", {}),
        selected_trace.get("candidate_prob_map", {}),
    )

    return (
        bbox_overlap >= float(bbox_iou_threshold)
        and candidate_sim >= float(candidate_similarity_threshold)
    )


def select_group_traces(group_trace, max_budget, bbox_iou_threshold, candidate_similarity_threshold):
    if max_budget <= 0:
        return [], []

    sorted_traces = sorted(
        group_trace,
        key=lambda t: compute_trace_priority(t),
        reverse=True,
    )

    selected = []
    dropped = []

    for trace in sorted_traces:
        if len(selected) >= max_budget:
            dropped.append(
                {
                    "source_type": trace.get("source_type"),
                    "bbox": trace.get("bbox"),
                    "reason": "budget_exceeded",
                    "priority": float(compute_trace_priority(trace)),
                }
            )
            continue

        redundant_with = None
        for kept in selected:
            if is_redundant_trace(
                trace=trace,
                selected_trace=kept,
                bbox_iou_threshold=bbox_iou_threshold,
                candidate_similarity_threshold=candidate_similarity_threshold,
            ):
                redundant_with = kept
                break

        if redundant_with is not None:
            dropped.append(
                {
                    "source_type": trace.get("source_type"),
                    "bbox": trace.get("bbox"),
                    "reason": "redundant",
                    "priority": float(compute_trace_priority(trace)),
                    "redundant_with_source_type": redundant_with.get("source_type"),
                    "redundant_with_bbox": redundant_with.get("bbox"),
                }
            )
            continue

        selected.append(trace)

    return selected, dropped


def rebuild_group_support_from_selected(candidate_answers, selected_group_trace):
    support_map = {answer: 0.0 for answer in candidate_answers}
    for trace in selected_group_trace:
        for item in trace.get("candidate_supports", []):
            answer = item.get("answer")
            if answer not in support_map:
                continue
            support_map[answer] += float(item.get("soft_support", 0.0))
    return {k: float(v) for k, v in support_map.items()}


def calibrate_group_traces(group_traces, temperatures):
    for group_name, traces in group_traces.items():
        temperature = max(1e-4, float(temperatures[group_name]))
        inv_temperature = 1.0 / temperature
        for trace in traces:
            supports = trace.get("candidate_supports", [])
            if not supports:
                trace["candidate_prob_map"] = {}
                continue
            powered = [
                max(float(item.get("candidate_prob", 0.0)), 1e-12)
                ** inv_temperature
                for item in supports
            ]
            total = sum(powered)
            probabilities = (
                [value / total for value in powered]
                if total > 1e-12
                else [1.0 / len(powered)] * len(powered)
            )
            effective_reliability = float(
                trace.get("effective_reliability", 0.0)
            )
            candidate_prob_map = {}
            for item, probability in zip(supports, probabilities):
                item["candidate_prob"] = float(probability)
                item["soft_support"] = float(
                    effective_reliability * probability
                )
                answer = item["answer"]
                candidate_prob_map[answer] = (
                    candidate_prob_map.get(answer, 0.0) + float(probability)
                )
            trace["candidate_prob_map"] = candidate_prob_map


def calibrate_candidates(items, temperatures):
    for item in items:
        for evidence in item.get("evidences", []):
            group_name = SOURCE_TO_GROUP.get(
                evidence.get("source_type"), "attention_local"
            )
            temperature = max(float(temperatures[group_name]), 1e-6)
            candidates = evidence.get("answer_candidates", [])
            raw = [max(float(c.get("candidate_prob", 0.0)), 0.0) for c in candidates]
            powered = [prob ** (1.0 / temperature) for prob in raw]
            total = sum(powered)
            if total <= 1e-12:
                powered = [1.0 for _ in raw]
                total = float(len(powered)) if powered else 1.0
            for candidate, old_prob, new_prob in zip(candidates, raw, powered):
                candidate["candidate_prob_uncalibrated"] = old_prob
                candidate["candidate_prob"] = float(new_prob / total)


def fuse(record, profile):
    """Fuse one generated evidence pool with its frozen historical settings."""
    config = profile.fusion
    item = deepcopy(record)
    temperatures = dict(zip(GROUP_ORDER, config.temperatures, strict=True))
    use_temperatures = config.temperatures != (1., 1., 1.)
    if use_temperatures and config.temperature_stage == 'candidate':
        calibrate_candidates([item], temperatures)
    if profile.dataset == 'vstar':
        item = normalize_trace_answer_fields(item, profile.dataset)
    answers = collect_candidate_answers(item)
    _, _, traces = build_group_supports_v3_1(item, answers, *config.cues, *config.trace)
    if use_temperatures and config.temperature_stage == 'group':
        calibrate_group_traces(traces, temperatures)
    kept = {}
    support = {}
    for group, budget in zip(GROUP_ORDER, config.budgets, strict=True):
        kept[group], _ = select_group_traces(traces[group], budget, *config.dedup)
        support[group] = rebuild_group_support_from_selected(answers, kept[group])
    fused = fuse_dirichlet_v3_1(
        candidate_answers=answers,
        group_raw_support=support,
        group_total_support={group: sum(mass.values()) for group, mass in support.items()},
        group_soft_trace=kept,
        tau=config.tau,
        group_weights=dict(zip(GROUP_ORDER, config.weights, strict=True)),
        sharpness_scale=1.,
        generation_scale=config.generation_scale,
        redundancy_scale=config.redundancy_scale,
    )
    return fused['final_answer_dirichlet_rich_v3_1'], fused['dirichlet_probs_rich_v3_1']
