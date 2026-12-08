"""Run a prepared main-table dataset on a frozen backbone."""

import json
import os
from types import SimpleNamespace

from .profiles import DOCVQA_HIGHRES, QWEN, describe


def load_records(data, limit, expected):
    annotations = data / 'data.json'
    image_root = data / 'images'
    if not annotations.is_file() or not image_root.is_dir():
        raise ValueError(f'Prepare {data}/data.json and {image_root}/ first (see README).')
    records = json.loads(annotations.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError(f'Expected a list in {annotations}.')
    records = records[:limit] if limit else records
    if len(records) != expected:
        raise ValueError(f'Expected {expected} examples; found {len(records)} in {annotations}.')

    seen = set()
    for row in records:
        if not isinstance(row, dict) or not {'id', 'question', 'labels'} <= row.keys():
            raise ValueError('Each example needs id, question, labels, and an image path.')
        sample_id = str(row['id'])
        if sample_id in seen:
            raise ValueError(f'Duplicate example ID: {sample_id}')
        seen.add(sample_id)
        image = image_path(image_root, row)
        if not image.is_file():
            raise ValueError(f'Missing image for {sample_id}: {image}')
    return records


def image_path(root, row):
    path = row.get('image_path')
    if not isinstance(path, str) or not path:
        raise ValueError(f'Missing or invalid image path for {row["id"]}.')
    return root / path


def build_backend(profile):
    import torch

    gpu_count = 2 if profile.backbone == QWEN else 1
    if torch.cuda.device_count() < gpu_count:
        raise ValueError(f'{profile.backbone} requires {gpu_count} visible CUDA GPU(s).')

    from transformers import AutoProcessor
    from . import inference

    options = SimpleNamespace(**{**inference.DEFAULTS, **profile.generation, 'task': profile.dataset})
    kwargs = {'torch_dtype': torch.bfloat16, 'low_cpu_mem_usage': True}
    if profile.backbone == QWEN:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_id = os.environ.get('MLLMS_KNOW_QWEN25_MODEL', 'Qwen/Qwen2.5-VL-7B-Instruct')
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, attn_implementation='sdpa', **kwargs,
        ).eval().to('cuda:0')
        model.config.output_attentions = False
        options.qwen25_attention_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, attn_implementation='eager', **kwargs,
        ).eval().to('cuda:1')
        options.qwen25_attention_model.config.output_attentions = True
        pixels = options.qwen25_max_pixels
        processor = AutoProcessor.from_pretrained(model_id, max_pixels=pixels)
        if hasattr(processor.image_processor, 'max_pixels'):
            processor.image_processor.max_pixels = pixels
        processor.image_processor.size['longest_edge'] = pixels
    else:
        from transformers import LlavaForConditionalGeneration

        model_id = os.environ.get('MLLMS_KNOW_LLAVA_MODEL', 'llava-hf/llava-1.5-7b-hf')
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id, attn_implementation='eager', **kwargs,
        ).eval().to('cuda:0')
        processor = AutoProcessor.from_pretrained(model_id)

    def generate(image, row):
        question = row['question']
        if profile.backbone == QWEN:
            return inference._run_qwen_ds_multi_evidence(image, question, model, processor, 224, options)

        result = inference._run_llava_ds_multi_evidence(image, question, model, processor, 336, options)
        if profile.dataset == 'docvqa':
            highres_options = SimpleNamespace(**{**vars(options), **DOCVQA_HIGHRES})
            detail = inference._run_llava_ds_multi_evidence(image, question, model, processor, 336, highres_options)
            replace_docvqa_crop(result, detail)
        return result

    return generate, model_id


def replace_docvqa_crop(base, highres):
    """Use the historical high-resolution top-k item, preserving the base trace."""
    original = base['evidences']
    detail = highres['evidences']
    kinds = [item['source_type'] for item in original]
    if kinds[:3] != ['original', 'same_layer_topk', 'multi_scale'] or len(kinds) not in (5, 6) or any(
        kind != 'grad_att' for kind in kinds[3:]
    ):
        raise ValueError(f'Unexpected DocVQA evidence layout: {kinds}')
    if [item['source_type'] for item in detail] != ['original', 'same_layer_topk']:
        raise ValueError('Unexpected high-resolution DocVQA evidence layout.')
    original[1] = detail[1]


def run(profile, data, out, limit):
    from PIL import Image
    from tqdm import tqdm
    from .metrics import score_prediction

    if out.exists():
        raise ValueError(f'Output already exists: {out}. Choose a new directory with --output.')
    records = load_records(data, limit, limit or profile.evaluated)
    generate, model_id = build_backend(profile)
    from .fusion import fuse

    results = []
    raw_points = mace_points = 0.
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'run_config.json', {
        **describe(profile), 'model_id': model_id, 'data': str(data), 'limit': limit,
    })
    for row in tqdm(records, desc=f'{profile.backbone}/{profile.dataset}'):
        with Image.open(image_path(data / 'images', row)) as image:
            evidence = generate(image.convert('RGB'), row)
        raw = evidence['original_answer']
        answer, posterior = fuse({**row, **evidence}, profile)
        raw_points += score_prediction(profile.dataset, row, raw)
        mace_points += score_prediction(profile.dataset, row, answer)
        results.append({**row, 'original_answer': raw, 'answer': answer, 'posterior': posterior})
        if len(results) % 50 == 0:
            save_json(out / 'predictions.json', results)

    save_json(out / 'predictions.json', results)
    n = len(results)
    summary = {
        'model': profile.backbone, 'model_id': model_id, 'dataset': profile.dataset,
        'n': n, 'subset': bool(limit and limit < profile.evaluated),
        'scores': {'raw': raw_points / n, 'mace': mace_points / n},
    }
    save_json(out / 'scores.json', summary)
    print(f'{profile.dataset}: {summary["scores"]["mace"]:.2f}% ({n} examples)')


def save_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
