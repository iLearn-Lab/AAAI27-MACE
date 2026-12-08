"""LLaVA relative attention and gradients."""

import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.measure import block_reduce
from .vision_utils import (
    high_pass_filter,
)


NUM_IMG_TOKENS = 576


NUM_PATCHES = 24


PATCH_SIZE = 14


IMAGE_RESOLUTION = 336


IMAGE_TOKEN_INDEX = 32000


ATT_LAYER = 14


def gradient_attention_llava(image, prompt, general_prompt, model, processor):
    """
    Generates an attention map using gradient-weighted attention from LLaVA model.

    This function computes attention maps from the LLaVA model and weights them by their
    gradients with respect to the loss. It focuses on the attention paid to image tokens
    in the final token prediction, highlighting regions relevant to the prompt.

    Args:
        image: Input image to analyze
        prompt: Text prompt for which to generate attention
        general_prompt: General text prompt (not directly used in this function)
        model: LLaVA model instance
        processor: LLaVA processor for preparing inputs

    Returns:
        att_map: A 2D numpy array of shape (NUM_PATCHES, NUM_PATCHES) representing
                the gradient-weighted attention map
    """
    model.zero_grad(set_to_none=True)

    # Prepare inputs
    inputs = processor(images=image, text=prompt, return_tensors="pt", padding=True).to(model.device, torch.bfloat16)
    pos = inputs['input_ids'][0].tolist().index(IMAGE_TOKEN_INDEX)

    # Compute loss
    outputs = model(**inputs, output_attentions=True)
    CE = nn.CrossEntropyLoss()
    zero_logit = outputs.logits[:, -1, :]
    true_class = torch.argmax(zero_logit, dim=1)
    loss = -CE(zero_logit, true_class)

    # Compute attention and gradients
    attention = outputs.attentions[ATT_LAYER]
    grads = torch.autograd.grad(loss, attention, retain_graph=False)
    grad_att = attention * F.relu(grads[0])

    # Compute the attention maps
    att_map = grad_att[0, :, -1, pos:pos+NUM_IMG_TOKENS].mean(dim=0).to(torch.float32).detach().cpu().numpy().reshape(NUM_PATCHES, NUM_PATCHES)

    del grad_att, grads, attention, loss, zero_logit, outputs, inputs
    torch.cuda.empty_cache()

    return att_map


def rel_attention_llava(image, prompt, general_prompt, model, processor):
    """
    Generates a relative attention map by comparing specific prompt attention to general prompt attention.

    This function computes attention maps for both a specific prompt and a general prompt in the LLaVA model,
    then calculates their ratio to highlight regions that are uniquely relevant to the specific prompt.
    It focuses on the attention paid to image tokens in the final token prediction.

    Args:
        image: Input image to analyze
        prompt: Specific text prompt for which to generate attention
        general_prompt: General text prompt for baseline comparison
        model: LLaVA model instance
        processor: LLaVA processor for preparing inputs

    Returns:
        att_map: A 2D numpy array of shape (NUM_PATCHES, NUM_PATCHES) representing
                the relative attention map (specific/general)
    """
    with torch.no_grad():
        # Prepare inputs for the prompt
        inputs = processor(images=image, text=prompt, return_tensors="pt", padding=True).to(model.device, torch.bfloat16)
        pos = inputs['input_ids'][0].tolist().index(IMAGE_TOKEN_INDEX)

        # Compute attention map for the 14th layer
        att_map = model(**inputs, output_attentions=True)['attentions'][ATT_LAYER][0, :, -1, pos:pos+NUM_IMG_TOKENS].mean(dim=0).to(torch.float32).detach().cpu().numpy().reshape(NUM_PATCHES, NUM_PATCHES)
        del inputs

        # Prepare inputs for the general prompt
        general_inputs = processor(images=image, text=general_prompt, return_tensors="pt", padding=True).to(model.device, torch.bfloat16)
        general_pos = general_inputs['input_ids'][0].tolist().index(IMAGE_TOKEN_INDEX)

        # Compute general attention map for the 14th layer
        general_att_map = model(**general_inputs, output_attentions=True)['attentions'][ATT_LAYER][0, :, -1, general_pos:general_pos+NUM_IMG_TOKENS].mean(dim=0).to(torch.float32).detach().cpu().numpy().reshape(NUM_PATCHES, NUM_PATCHES)
        del general_inputs
    torch.cuda.empty_cache()
    # Normalize attention map
    att_map = att_map / general_att_map

    return att_map


def pure_gradient_llava(image, prompt, general_prompt, model, processor):
    """
    Generates a gradient-based attention map using direct image gradients in LLaVA.

    This function computes gradients of the loss with respect to the input image pixels
    for both specific and general prompts. It then calculates their ratio and applies
    a high-pass filter to highlight fine-grained details that are uniquely relevant to the specific prompt.

    Args:
        image: Input image to analyze
        prompt: Specific text prompt for which to generate gradients
        general_prompt: General text prompt for baseline comparison
        model: LLaVA model instance
        processor: LLaVA processor for preparing inputs

    Returns:
        grad: A 2D numpy array representing the processed gradient map highlighting
              regions relevant to the specific prompt
    """
    # Apply high pass filter
    high_pass = high_pass_filter(image, IMAGE_RESOLUTION, reduce=False)

    criterion = nn.CrossEntropyLoss()

    def compute_pixel_grad(prompt_text):
        model.zero_grad(set_to_none=True)
        inputs = processor(images=image, text=prompt_text, return_tensors="pt", padding=True).to(model.device, torch.bfloat16)
        inputs['pixel_values'].requires_grad = True
        logits = model(**inputs, output_hidden_states=False).logits[:, -1, :]
        target = torch.argmax(logits, dim=1)
        loss = -criterion(logits, target)
        grads = torch.autograd.grad(loss, inputs['pixel_values'], retain_graph=False)[0]
        grad_array = grads.to(torch.float32).detach().cpu().numpy().squeeze().transpose(1, 2, 0)
        del grads, loss, target, logits, inputs
        torch.cuda.empty_cache()
        return grad_array

    grads = compute_pixel_grad(prompt)
    general_grads = compute_pixel_grad(general_prompt)

    # Compute gradient norms
    grad = np.linalg.norm(grads, axis=2)
    general_grad = np.linalg.norm(general_grads, axis=2)

    # Normalize and apply high pass filter
    grad = grad / general_grad
    high_pass = high_pass > np.median(high_pass)
    grad = grad * high_pass

    # Reduce gradient block size
    grad = block_reduce(grad, block_size=(PATCH_SIZE, PATCH_SIZE), func=np.mean)

    return grad
