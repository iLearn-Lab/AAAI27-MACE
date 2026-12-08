"""Frozen candidate-generation and fusion settings for Table 1."""

from dataclasses import asdict, dataclass, field, replace


QWEN = 'qwen2.5-vl-7b'
LLAVA = 'llava-1.5-7b'
SIZES = {'textvqa': 5000, 'docvqa': 5349, 'pope': 9000, 'vstar': 191}


@dataclass(frozen=True)
class Fusion:
    cues: tuple = (.4, .3, .3)
    tau: float = 1.
    weights: tuple = (1., .9, .9)
    budgets: tuple = (1, 6, 6)
    trace: tuple = (.6, .4, .5)
    generation_scale: float = 1.
    redundancy_scale: float = 1.2
    dedup: tuple = (.6, .8)
    temperatures: tuple = (1., 1., 1.)
    temperature_stage: str = 'candidate'


@dataclass(frozen=True)
class Profile:
    backbone: str
    dataset: str
    generation: dict
    fusion: Fusion = field(default_factory=Fusion)
    evaluated: int = 0


_COMPACT = {
    'ds_top_k': 1,
    'ds_gradient_top_k': 1,
    'ds_grad_att_top_k': 1,
    'ds_pure_grad_top_k': 0,
    'ds_enable_grad_att': 1,
    'ds_enable_pure_grad': 0,
    'ds_bbox_expansions': '1.0,1.2,1.5',
    'ds_gradient_bbox_expansions': '1.0,1.2',
    'ds_gradient_proposal_mode': 'window',
    'ds_grad_att_proposal_mode': 'window',
    'ds_iou_dedup': .6,
    'ds_max_evidences': 6,
    'ds_answer_topk': 3,
    'ds_local_answer_topk': 3,
    'ds_trace_topk': 5,
    'ds_trace_steps': 5,
    'ds_include_generation_trace': 1,
    'ds_strict_local_prompt': 1,
    'ds_enable_local_clean_filter': 1,
}
_QWEN = {**_COMPACT, 'ds_layers': '22', 'qwen25_max_pixels': 294912}
_LLAVA = {**_COMPACT, 'ds_layers': '14'}
_LLAVA_DUAL = {
    **_LLAVA,
    'llava_local_view_mode': 'dualview',
    'ds_gradient_top_k': 3,
    'ds_grad_att_top_k': 3,
    'ds_bbox_expansions': '1.0,1.2',
    'ds_gradient_bbox_expansions': '1.0',
    'ds_gradient_use_local_prompt': 1,
}
DOCVQA_HIGHRES = {
    **_LLAVA,
    'llava_docvqa_highres_relatt': 1,
    'llava_docvqa_adaptive_evidence': 0,
    'llava_local_view_mode': 'dualview',
    'ds_gradient_top_k': 0,
    'ds_grad_att_top_k': 0,
    'ds_enable_grad_att': 0,
    'ds_bbox_expansions': '1.0',
    'ds_max_evidences': 2,
    'ds_trace_topk': 3,
    'ds_trace_steps': 3,
    'ds_strict_local_prompt': 0,
    'ds_enable_local_clean_filter': 0,
}

_PROFILES = (
    Profile(QWEN, 'textvqa', _QWEN),
    Profile(QWEN, 'docvqa', _QWEN),
    Profile(QWEN, 'pope', {**_QWEN, 'ds_yes_no_prompt': 1}, Fusion(
        tau=.6, weights=(3., .3, .3), budgets=(1, 1, 1),
        redundancy_scale=1.4, dedup=(.85, .9),
    )),
    Profile(LLAVA, 'textvqa', _LLAVA_DUAL, Fusion(
        weights=(1., 1., .8), budgets=(1, 2, 3), redundancy_scale=1.,
    )),
    Profile(LLAVA, 'docvqa', _LLAVA_DUAL, Fusion(
        cues=(.8, .1, .1), tau=2., weights=(1., .9, 1.2), budgets=(1, 2, 2),
        trace=(.6, .4, 1.), generation_scale=1.25, redundancy_scale=1.,
        dedup=(1.01, .8), temperatures=(.55, .3, .8), temperature_stage='group',
    )),
    Profile(LLAVA, 'pope', {
        **_LLAVA, 'llava_local_view_mode': 'native_two_image', 'ds_yes_no_prompt': 1,
    }, Fusion(tau=.9, weights=(1.1, .8, .8), budgets=(1, 2, 3), redundancy_scale=1.)),
    Profile(LLAVA, 'vstar', {
        **_LLAVA,
        'llava_vstar_highres_relatt': 1,
        'llava_vstar_vicrop_compatible_dual': 1,
        'llava_vstar_input_variant': 'full_crop',
        'llava_vstar_crop_preprocess': 'none',
        'llava_vstar_gradient_crop_only': 0,
        'llava_vstar_grad_att_crop_only': 1,
        'llava_vstar_pure_grad_crop_only': 0,
        'llava_vstar_original_candidate_temperature': 1.5,
        'llava_vstar_attention_candidate_temperature': .75,
        'llava_vstar_gradient_candidate_temperature': 1.5,
        'llava_local_view_mode': 'native_two_image', 'llava_native_prompt_style': 'simple',
        'ds_pure_grad_top_k': 1, 'ds_enable_pure_grad': 1,
        'ds_bbox_expansions': '1.0,1.2', 'ds_gradient_bbox_expansions': '1.0',
        'ds_pure_grad_proposal_mode': 'window', 'ds_answer_topk': 4,
        'ds_local_answer_topk': 4, 'ds_gradient_use_local_prompt': 1,
    }),
)

PROFILES = {(profile.backbone, profile.dataset): profile for profile in _PROFILES}


def with_size(profile):
    return replace(profile, evaluated=profile.evaluated or SIZES[profile.dataset])


def describe(profile):
    config = asdict(profile)
    if (profile.backbone, profile.dataset) == (LLAVA, 'docvqa'):
        config['highres_topk'] = DOCVQA_HIGHRES.copy()
    return config
