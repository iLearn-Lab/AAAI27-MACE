"""Qwen visual inputs, attention/gradient localization and crop proposals."""
import base64
import math
from io import BytesIO

import numpy as np
import torch
from qwen_vl_utils import process_vision_info
from torch import nn
from torch.nn import functional as F

from sdea import bbox_iou


def encode_base64(image):
    """
    Encodes a PIL image to a base64 string.
    """
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def prepare_qwen2_5_input(messages, processor):

    """
    Prepare the input for Qwen2.5VL.
    """

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")

    return inputs


def bbox_from_att_image_adaptive(att_map, image_size, bbox_size=336):
    """
    Generates an adaptive bounding box for original image from an attention map.

    This function finds the region with the highest attention in the attention map
    and creates a bounding box around it. It tries different crop ratios and selects
    the one that produces the sharpest attention difference.

    Args:
        att_map: A 2D numpy array representing the attention map (e.g., 24x24 for LLaVA or 16x16 for BLIP)
        image_size: Tuple of (width, height) of the original image
        bbox_size: Base size for the bounding box (default: 336)

    Returns:
        tuple: (x1, y1, x2, y2) coordinates of the bounding box in the original image
    """

    # the ratios corresponds to the bounding box we are going to crop the image
    ratios = [1, 1.2, 1.4, 1.6, 1.8, 2]

    max_att_poses = []
    differences = []
    block_nums = []

    for ratio in ratios:
        # perform a bbox_size*r width and bbox_size*r height crop, where bbox_size is the size of the model's original image input resolution. (336 for LLaVA, 224 for BLIP)

        # the size of each block in the attention map, in the original image
        block_size = image_size[0] / att_map.shape[1], image_size[1] / att_map.shape[0]

        # if I want a bbox_size*r width and bbox_size*r height crop from the original image, the number of blocks I need (x, y)
        block_num = min(int(bbox_size*ratio/block_size[0]), att_map.shape[1]), min(int(bbox_size*ratio/block_size[1]), att_map.shape[0])
        if att_map.shape[1]-block_num[0] < 1 and att_map.shape[0]-block_num[1] < 1:
            if ratio == 1:
                return 0, 0, image_size[0], image_size[1]
            else:
                continue
        block_nums.append((block_num[0], block_num[1]))

        # attention aggregation map
        sliding_att = np.zeros((att_map.shape[0]-block_num[1]+1, att_map.shape[1]-block_num[0]+1))
        max_att = -np.inf
        max_att_pos = (0, 0)

        # sliding window to find the block with the highest attention
        for x in range(att_map.shape[1]-block_num[0]+1):
            for y in range(att_map.shape[0]-block_num[1]+1):
                att = att_map[y:y+block_num[1], x:x+block_num[0]].sum()
                sliding_att[y, x] = att
                if att > max_att:
                    max_att = att
                    max_att_pos = (x, y)

        # we have the position of max attention, we can calculate the difference between the max attention and the average of its adjacent attentions, to see if it is sharp enough, the more difference, the sharper
        # we choose the best ratio r according to their attention difference
        adjcent_atts = []
        if max_att_pos[0] > 0:
            adjcent_atts.append(sliding_att[max_att_pos[1], max_att_pos[0]-1])
        if max_att_pos[0] < sliding_att.shape[1]-1:
            adjcent_atts.append(sliding_att[max_att_pos[1], max_att_pos[0]+1])
        if max_att_pos[1] > 0:
            adjcent_atts.append(sliding_att[max_att_pos[1]-1, max_att_pos[0]])
        if max_att_pos[1] < sliding_att.shape[0]-1:
            adjcent_atts.append(sliding_att[max_att_pos[1]+1, max_att_pos[0]])
        difference = (max_att - np.mean(adjcent_atts)) / (block_num[0] * block_num[1])
        differences.append(difference)
        max_att_poses.append(max_att_pos)
    max_att_pos = max_att_poses[np.argmax(differences)]
    block_num = block_nums[np.argmax(differences)]
    selected_bbox_size = bbox_size * ratios[np.argmax(differences)]

    x_center = int(max_att_pos[0] * block_size[0] + block_size[0] * block_num[0] / 2)
    y_center = int(max_att_pos[1] * block_size[1] + block_size[1] * block_num[1] / 2)

    x_center = selected_bbox_size//2 if x_center < selected_bbox_size//2 else x_center
    y_center = selected_bbox_size//2 if y_center < selected_bbox_size//2 else y_center
    x_center = image_size[0] - selected_bbox_size//2 if x_center > image_size[0] - selected_bbox_size//2 else x_center
    y_center = image_size[1] - selected_bbox_size//2 if y_center > image_size[1] - selected_bbox_size//2 else y_center

    x1 = max(0, x_center - selected_bbox_size//2)
    y1 = max(0, y_center - selected_bbox_size//2)
    x2 = min(image_size[0], x_center + selected_bbox_size//2)
    y2 = min(image_size[1], y_center + selected_bbox_size//2)

    return x1, y1, x2, y2


ATT_LAYER = 22


EPS = 1e-8


def _as_image_list(image_or_images):
    if isinstance(image_or_images, (list, tuple)):
        return list(image_or_images)
    return [image_or_images]


def _build_qwen_inputs(image, prompt, general_prompt, processor, device, dtype=torch.bfloat16):
    """
    Prepare prompt/general prompt inputs for one image.
    """

    messages, general_messages = _build_qwen_messages(image, prompt, general_prompt)
    inputs = prepare_qwen2_5_input(messages, processor).to(device, dtype)
    general_inputs = prepare_qwen2_5_input(general_messages, processor).to(device, dtype)
    return inputs, general_inputs


def _build_qwen_messages(image, prompt, general_prompt):
    """
    Build image-text and image-general_prompt message pairs for Qwen2.5-VL.
    """

    images = _as_image_list(image)
    content = []
    general_content = []
    for item in images:
        image_str = encode_base64(item)
        payload = {"type": "image", "image": f"data:image;base64,{image_str}"}
        content.append(payload)
        general_content.append(dict(payload))
    content.append({"type": "text", "text": prompt})
    general_content.append({"type": "text", "text": general_prompt})

    messages = [
        {
            "role": "user",
            "content": content,
        }
    ]
    general_messages = [
        {
            "role": "user",
            "content": general_content,
        }
    ]
    return messages, general_messages


def _extract_att_metadata(inputs, processor):
    """
    Extract image token range and 2D attention map shape from Qwen inputs.
    """

    att_shape = (inputs["image_grid_thw"][0, 1:] / 2).cpu().numpy().astype(int).tolist()

    vision_start_token_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_token_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")

    token_ids = inputs["input_ids"].tolist()[0]
    pos = token_ids.index(vision_start_token_id) + 1
    pos_end = token_ids.index(vision_end_token_id)
    return att_shape, pos, pos_end


def _sanitize_layer_ids(layer_ids, num_layers):
    """
    Clamp and deduplicate requested layer ids so they are valid for the current model.
    """

    valid_ids = []
    seen = set()
    for layer_id in layer_ids:
        clamped = int(max(0, min(layer_id, num_layers - 1)))
        if clamped not in seen:
            seen.add(clamped)
            valid_ids.append(clamped)
    return valid_ids


def _select_qwen_target_layer(num_layers):
    """
    Pick one valid Qwen attention layer for gradient-weighted attention.
    """

    return int(max(0, min(ATT_LAYER, num_layers - 1)))


def rel_attention_qwen2_5_multi_layers(image, prompt, general_prompt, model, processor, layer_ids):
    """
    Compute relative attention maps for multiple layers with one prompt/general pair.

    Returns:
        dict[int, np.ndarray]: layer_id -> 2D relative attention map
    """

    inputs, general_inputs = _build_qwen_inputs(
        image=image,
        prompt=prompt,
        general_prompt=general_prompt,
        processor=processor,
        device=model.device,
    )

    att_shape, pos, pos_end = _extract_att_metadata(inputs, processor)

    outputs = model(**inputs, output_attentions=True, return_dict=True, use_cache=False)
    general_outputs = model(**general_inputs, output_attentions=True, return_dict=True, use_cache=False)

    if outputs.attentions is None or general_outputs.attentions is None:
        raise RuntimeError(
            "Qwen2.5 attentions are None. Please use eager attention implementation "
            "(attn_implementation='eager') for qwen2_5 runs."
        )

    valid_layer_ids = _sanitize_layer_ids(layer_ids, len(outputs.attentions))
    layer_to_att_map = {}

    for layer_id in valid_layer_ids:
        att = (
            outputs.attentions[layer_id][0, :, -1, pos:pos_end]
            .mean(dim=0)
            .to(torch.float32)
            .detach()
            .cpu()
            .numpy()
        )
        general_att = (
            general_outputs.attentions[layer_id][0, :, -1, pos:pos_end]
            .mean(dim=0)
            .to(torch.float32)
            .detach()
            .cpu()
            .numpy()
        )

        att_map = att / (general_att + EPS)
        layer_to_att_map[layer_id] = att_map.reshape(att_shape)

    return layer_to_att_map


def gradient_attention_qwen2_5(image, prompt, general_prompt, model, processor):
    """
    Compute one gradient-weighted attention map for Qwen2.5-VL.
    """

    inputs, _ = _build_qwen_inputs(
        image=image,
        prompt=prompt,
        general_prompt=general_prompt,
        processor=processor,
        device=model.device,
    )
    att_shape, pos, pos_end = _extract_att_metadata(inputs, processor)

    outputs = model(**inputs, output_attentions=True, return_dict=True, use_cache=False)
    if outputs.attentions is None:
        raise RuntimeError(
            "Qwen2.5 attentions are None. Please use eager attention implementation "
            "(attn_implementation='eager') for qwen2_5 runs."
        )

    criterion = nn.CrossEntropyLoss()
    zero_logit = outputs.logits[:, -1, :]
    true_class = torch.argmax(zero_logit, dim=1)
    loss = -criterion(zero_logit, true_class)

    target_layer = _select_qwen_target_layer(len(outputs.attentions))
    attention = outputs.attentions[target_layer]
    grads = torch.autograd.grad(loss, attention, retain_graph=False)[0]
    grad_att = attention * F.relu(grads)

    att_map = (
        grad_att[0, :, -1, pos:pos_end]
        .mean(dim=0)
        .to(torch.float32)
        .detach()
        .cpu()
        .numpy()
        .reshape(att_shape)
    )
    return att_map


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
