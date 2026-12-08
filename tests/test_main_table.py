"""Small tests for the runner; no weights, GPU, or dataset download required."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mace import inference
from mace.__main__ import main
from mace.fusion import fuse
from mace.metrics import score_prediction
from mace.profiles import DOCVQA_HIGHRES, LLAVA, PROFILES, QWEN, with_size
from mace.runner import load_records, replace_docvqa_crop, run


def evidence(answer, source='original'):
    return {
        'source_type': source, 'answer': answer, 'normalized_answer': answer,
        'text_confidence': .9, 'visual_confidence': .5, 'consistency_score': .8,
        'answer_candidates': [{'answer': answer, 'normalized_answer': answer, 'candidate_prob': 1.}],
    }


QUESTIONS = {
    'textvqa': ({'question': 'What is the number?', 'labels': ['2']}, 'two'),
    'docvqa': ({'question': 'Which company?', 'labels': ['Example Firm Ltd']}, 'example firm'),
    'pope': ({'question': 'Is there a cup?', 'labels': 'yes'}, 'yes'),
    'vstar': ({'question': 'Which color?\n(A) red\n(B) white\n(C) black\n(D) blue', 'labels': ['B']}, 'B'),
}


class MainTable(unittest.TestCase):
    def test_cli_only_offers_released_pairs(self):
        out = io.StringIO()
        with patch('sys.argv', ['run.sh', '--list']), redirect_stdout(out):
            main()
        expected = {(model, dataset) for model in (QWEN, LLAVA) for dataset in ('textvqa', 'docvqa', 'pope')}
        self.assertEqual({tuple(line.split()) for line in out.getvalue().splitlines()}, expected | {(LLAVA, 'vstar')})

        out = io.StringIO()
        with patch('sys.argv', ['run.sh', '--dry-run']), redirect_stdout(out):
            main()
        config = json.loads(out.getvalue())
        self.assertEqual((config['backbone'], config['dataset'], config['evaluated']), (QWEN, 'textvqa', 5000))

        for model, dataset in ((QWEN, 'vstar'), (QWEN, 'mmmu'), (LLAVA, 'mmmu')):
            with self.subTest(model=model, dataset=dataset), patch(
                'sys.argv', ['run.sh', '--model', model, '--dataset', dataset, '--dry-run'],
            ), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failed:
                main()
            self.assertEqual(failed.exception.code, 2)

    def test_every_profile_resolves_and_fuses(self):
        for key, profile in PROFILES.items():
            row, truth = QUESTIONS[profile.dataset]
            item = {**row, 'evidences': [evidence(truth)], 'candidate_answers': [truth]}
            with self.subTest(key=key):
                prediction, posterior = fuse(item, profile)
                self.assertTrue(math.isclose(sum(posterior.values()), 1.))
                self.assertEqual(score_prediction(profile.dataset, row, prediction), 100.)

    def test_docvqa_replacement_keeps_other_items(self):
        base = {'evidences': [evidence('original'), evidence('low', 'same_layer_topk'),
                              evidence('scale', 'multi_scale'), evidence('grad', 'grad_att'),
                              evidence('grad2', 'grad_att')]}
        detail = {'evidences': [evidence('other'), evidence('high', 'same_layer_topk')]}
        replace_docvqa_crop(base, detail)
        self.assertEqual([e['answer'] for e in base['evidences']], ['original', 'high', 'scale', 'grad', 'grad2'])
        with self.assertRaisesRegex(ValueError, 'high-resolution DocVQA'):
            replace_docvqa_crop(base, {'evidences': []})

    def test_evidence_layouts_with_stubbed_model_outputs(self):
        image = Image.new('RGB', (768, 768))
        heatmap = np.zeros((24, 24), dtype=float)
        heatmap[12, 12] = 1.
        model = SimpleNamespace(zero_grad=lambda **_: None)
        layout_qwen = ['original', 'same_layer_topk', 'multi_scale', 'multi_scale', 'grad_att', 'grad_att']
        layout_llava = ['original', 'same_layer_topk', 'multi_scale', 'grad_att', 'grad_att', 'grad_att']
        layout_vstar = ['original', 'same_layer_adaptive', 'same_layer_topk', 'multi_scale', 'grad_att', 'pure_grad']
        cases = (
            (QWEN, 'textvqa', layout_qwen), (QWEN, 'docvqa', layout_qwen), (QWEN, 'pope', layout_qwen),
            (LLAVA, 'textvqa', layout_llava), (LLAVA, 'docvqa', layout_llava),
            (LLAVA, 'pope', layout_qwen), (LLAVA, 'vstar', layout_vstar),
        )
        for model_name, dataset, expected in cases:
            row, answer = QUESTIONS[dataset]
            profile = PROFILES[model_name, dataset]
            args = SimpleNamespace(**{**inference.DEFAULTS, **profile.generation, 'task': dataset})

            def decode(*_args, **_kwargs):
                return {**evidence(answer), 'avg_token_logprob': -.1, 'num_img_tokens': 576,
                        'fallback_used': False, 'generation_trace': {}}

            def topk(**kwargs):
                return [{'bbox': [offset, offset, offset + 200, offset + 200]}
                        for offset in [40, 260, 480][:kwargs['top_k']]]

            with self.subTest(model=model_name, dataset=dataset), patch.multiple(
                inference,
                generate_qwen_answer_with_confidence=decode,
                _generate_standard_answer_with_confidence=decode,
                _generate_llava_vicrop_compatible_dual_answer_with_confidence=decode,
                _score_llava_vstar_option_candidates=lambda **_: evidence(answer)['answer_candidates'],
                rel_attention_qwen2_5_multi_layers=lambda **_: {22: heatmap},
                rel_attention_llava=lambda *_a, **_kw: heatmap,
                gradient_attention_llava=lambda *_a, **_kw: heatmap,
                gradient_attention_qwen2_5=lambda **_: heatmap,
                pure_gradient_llava=lambda *_a, **_kw: heatmap,
                pure_gradient_qwen2_5=lambda **_: heatmap,
                propose_topk_bboxes_from_att_map=topk,
            ):
                generate = inference._run_qwen_ds_multi_evidence if model_name == QWEN else inference._run_llava_ds_multi_evidence
                result = generate(image, row['question'], model, None, 224 if model_name == QWEN else 336, args)
                self.assertEqual([e['source_type'] for e in result['evidences']], expected)
                if (model_name, dataset) == (LLAVA, 'docvqa'):
                    highres_args = SimpleNamespace(**{**vars(args), **DOCVQA_HIGHRES})
                    detail = generate(image, row['question'], model, None, 336, highres_args)
                    replace_docvqa_crop(result, detail)
                predicted, _ = fuse({**row, **result}, profile)
                self.assertEqual(score_prediction(dataset, row, predicted), 100.)

    def test_dataset_checks_and_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            (data / 'images').mkdir(parents=True)
            Image.new('RGB', (2, 2)).save(data / 'images/tile.png')
            for profile in PROFILES.values():
                with self.subTest(model=profile.backbone, dataset=profile.dataset):
                    row, truth = QUESTIONS[profile.dataset]
                    fixture = {'id': 'test-1', 'image_path': 'tile.png', **row}
                    (data / 'data.json').write_text(json.dumps([fixture]), encoding='utf-8')
                    out = root / f'{profile.backbone}-{profile.dataset}'
                    def generate(image, query):
                        self.assertEqual(image.mode, 'RGB')
                        self.assertEqual(query['id'], 'test-1')
                        return {'original_answer': 'unknown', 'evidences': [evidence(truth)]}
                    with patch('mace.runner.build_backend', return_value=(generate, 'test-model')):
                        run(with_size(profile), data, out, 1)
                    result = json.loads((out / 'scores.json').read_text(encoding='utf-8'))
                    self.assertTrue(result['subset'])
                    self.assertEqual(result['scores']['mace'], 100.)
                    self.assertEqual(result['n'], 1)
                    config = json.loads((out / 'run_config.json').read_text(encoding='utf-8'))
                    self.assertEqual(config['generation'], profile.generation)
                    self.assertEqual(config['model_id'], 'test-model')
                    self.assertEqual(config['limit'], 1)
                    with self.assertRaisesRegex(ValueError, 'Output already exists'):
                        run(with_size(profile), data, out, 1)

            with self.assertRaisesRegex(ValueError, 'Expected 2 examples'):
                load_records(data, 0, 2)
            (data / 'data.json').write_text(json.dumps([fixture, fixture]), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Duplicate example ID'):
                load_records(data, 0, 2)


if __name__ == '__main__':
    unittest.main()
