"""Qwen2.5-VL relative attention and gradients."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.measure import block_reduce
from .vision_utils import (
    encode_base64,
    high_pass_filter,
    prepare_qwen2_5_input,
)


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


def _resize_high_pass_mask(image, target_h, target_w):
    """
    Build one resized high-pass mask aligned to the current pixel grid.
    """

    base_res = max(int(target_h), int(target_w))
    high_pass = high_pass_filter(image, base_res, reduce=False)
    high_pass_tensor = torch.from_numpy(high_pass).unsqueeze(0).unsqueeze(0).to(torch.float32)
    resized = F.interpolate(
        high_pass_tensor,
        size=(int(target_h), int(target_w)),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    threshold = torch.median(resized)
    return (resized > threshold).to(torch.float32)


def _qwen_gradient_tensor_to_map(grad_tensor, att_shape):
    """
    Convert one Qwen pixel-gradient tensor into a 2D importance map aligned to attention shape.
    """

    grad_tensor = grad_tensor.to(torch.float32).detach().cpu()
    target_h, target_w = int(att_shape[0]), int(att_shape[1])
    target_area = target_h * target_w

    # Qwen often flattens visual patches instead of keeping a CxHxW image tensor.
    if grad_tensor.ndim == 4:
        if grad_tensor.shape[0] == 1:
            grad_tensor = grad_tensor[0]
        if grad_tensor.ndim == 3:
            return torch.linalg.norm(grad_tensor, dim=0)

    if grad_tensor.ndim == 3:
        if grad_tensor.shape[0] == 1:
            flat = grad_tensor[0].reshape(-1)
            if flat.numel() == target_area:
                return flat.reshape(target_h, target_w)
        return torch.linalg.norm(grad_tensor, dim=0)

    if grad_tensor.ndim == 2:
        if grad_tensor.shape == torch.Size([target_h, target_w]):
            return grad_tensor
        # Qwen may already return one dense image-plane gradient map.
        return F.adaptive_avg_pool2d(
            grad_tensor.unsqueeze(0).unsqueeze(0),
            output_size=(target_h, target_w),
        )[0, 0]

    if grad_tensor.ndim == 1 and grad_tensor.numel() == target_area:
        return grad_tensor.reshape(target_h, target_w)

    # Some builds expose a dense 2D tensor through a flattened view.
    if grad_tensor.ndim == 1 and grad_tensor.numel() > target_area:
        side_h = int(round(math.sqrt(grad_tensor.numel())))
        if side_h > 0 and grad_tensor.numel() % side_h == 0:
            side_w = int(grad_tensor.numel() / side_h)
            dense = grad_tensor.reshape(side_h, side_w)
            return F.adaptive_avg_pool2d(
                dense.unsqueeze(0).unsqueeze(0),
                output_size=(target_h, target_w),
            )[0, 0]

    raise RuntimeError(
        f"Unsupported Qwen gradient shape {tuple(grad_tensor.shape)} for attention shape {(target_h, target_w)}."
    )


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


def pure_gradient_qwen2_5(image, prompt, general_prompt, model, processor):
    """
    Compute one direct input-gradient importance map for Qwen2.5-VL.
    """

    inputs, general_inputs = _build_qwen_inputs(
        image=image,
        prompt=prompt,
        general_prompt=general_prompt,
        processor=processor,
        device=model.device,
    )
    att_shape, _, _ = _extract_att_metadata(inputs, processor)

    inputs["pixel_values"].requires_grad_(True)
    general_inputs["pixel_values"].requires_grad_(True)

    criterion = nn.CrossEntropyLoss()

    outputs = model(**inputs, output_hidden_states=False, return_dict=True, use_cache=False)
    zero_logit = outputs.logits[:, -1, :]
    true_class = torch.argmax(zero_logit, dim=1)
    loss = -criterion(zero_logit, true_class)
    grads = torch.autograd.grad(loss, inputs["pixel_values"], retain_graph=False)[0]

    general_outputs = model(
        **general_inputs,
        output_hidden_states=False,
        return_dict=True,
        use_cache=False,
    )
    general_zero_logit = general_outputs.logits[:, -1, :]
    general_true_class = torch.argmax(general_zero_logit, dim=1)
    general_loss = -criterion(general_zero_logit, general_true_class)
    general_grads = torch.autograd.grad(general_loss, general_inputs["pixel_values"], retain_graph=False)[0]

    grad_map = _qwen_gradient_tensor_to_map(grads, att_shape)
    general_grad_map = _qwen_gradient_tensor_to_map(general_grads, att_shape)
    grad_ratio = grad_map / (general_grad_map + EPS)

    target_h, target_w = int(grad_ratio.shape[0]), int(grad_ratio.shape[1])
    high_pass_mask = _resize_high_pass_mask(image, target_h, target_w)
    grad_ratio = grad_ratio * high_pass_mask

    return grad_ratio.numpy()
