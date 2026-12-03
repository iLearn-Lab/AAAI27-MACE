"""Structured Dirichlet Evidence Aggregation; no model calls or labels required."""
import difflib
import math
import re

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


def evidence_strength(text_confidence, visual_confidence, consistency_score, alpha, beta, gamma):
    """
    Weighted evidence strength scalar.
    """

    return float(alpha * text_confidence + beta * visual_confidence + gamma * consistency_score)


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


def clamp01(value):
    return float(max(0.0, min(1.0, float(value))))


def normalized_entropy(prob_map):
    probs = [float(v) for v in prob_map.values() if float(v) > 1e-12]
    if len(prob_map) <= 1 or not probs:
        return 0.0
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    max_entropy = math.log(max(len(prob_map), 2))
    return float(entropy / max(max_entropy, 1e-12))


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


def fuse(evidences):
    """Return the winning answer and posterior mean from the six-view protocol."""
    # Primary answers come first in sorted order; then add candidates in family
    # order. This preserves the original implementation's tie-breaking.
    answers = dict.fromkeys(sorted({e["normalized_answer"] or "<empty>" for e in evidences}))
    for family in SOURCE_TO_GROUP:
        for e in evidences:
            if e["source_type"] == family:
                for c in e.get("answer_candidates", []):
                    answers.setdefault(normalize_answer(c.get("normalized_answer", c.get("answer", ""))), None)
    if not answers:
        answers["<empty>"] = None

    groups = {name: [] for name in GROUP_ORDER}
    for e in evidences:
        reliability = compute_effective_reliability(e, .4, .3, .3, .6, .4, .5)
        weight = reliability["effective_reliability"]
        candidates = [(a, p) for a, p in normalize_candidate_probs(e.get("answer_candidates", [])) if a in answers]
        groups[SOURCE_TO_GROUP[e["source_type"]]].append({
            "bbox": e.get("bbox"),
            "effective_reliability": weight,
            "generation_confidence": reliability["generation_confidence"],
            "candidate_prob_map": dict(candidates),
            "candidate_supports": [{"answer": a, "candidate_prob": p, "soft_support": weight*p} for a, p in candidates],
        })

    alpha = dict.fromkeys(answers, 1.0)
    for name, group_weight, budget in zip(GROUP_ORDER, (1., .9, .9), (1, 6, 6)):
        kept = []
        for trace in sorted(groups[name], key=compute_trace_priority, reverse=True):
            if len(kept) == budget:
                break
            if not any(is_redundant_trace(trace, prev, .6, .8) for prev in kept):
                kept.append(trace)
        support = dict.fromkeys(answers, 0.0)
        for trace in kept:
            for c in trace["candidate_supports"]:
                support[c["answer"]] += c["soft_support"]
        credibility = compute_group_discount_components(
            name, support, sum(support.values()), kept, 1., 1., 1., 1.2
        )["discount_lambda"]
        for answer in answers:
            alpha[answer] += group_weight * credibility * support[answer]
    total = sum(alpha.values())
    posterior = {a: count / total for a, count in alpha.items()}
    return max(posterior, key=posterior.get), posterior
