"""Offline regression checks for AIGC scoring, video sampling and local-only options."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from evalscope.backend.aigc_eval.arguments import AIGCToolConfig
from evalscope.backend.aigc_eval.backend_manager import AIGCBackendManager
from evalscope.backend.aigc_eval.models.img2img import Img2ImgModel
from evalscope.backend.aigc_eval.models.txt2video import Txt2VideoModel


def _config(tmp_path, tool, **kwargs):
    return AIGCToolConfig.model_validate({
        'tool': tool, 'model': {'model_name_or_path': 'test-model', 'api_base': 'https://example.test/v1'},
        'generate': {'seed': 42},
        'eval': {'output_dir': str(tmp_path), 'custom_prompt': '一只猫', 'metrics': ['clip_score']},
        **kwargs,
    })


@pytest.mark.parametrize('tool', ['txt2img', 'txt2video'])
@pytest.mark.parametrize('custom_prompt', [None, 'custom override'])
def test_selected_prompts_execute_in_order(tmp_path, monkeypatch, tool, custom_prompt):
    from evalscope.backend.aigc_eval.models.txt2img import Txt2ImgModel
    model = Txt2ImgModel if tool == 'txt2img' else Txt2VideoModel
    calls = []

    def generate(self, prompts, **kwargs):
        calls.extend(prompts)
        if tool == 'txt2img':
            return [Image.new('RGB', (8, 8))]
        return [{'video_path': None, 'frames': []}]

    monkeypatch.setattr(model, 'load', lambda self: None)
    monkeypatch.setattr(model, 'generate', generate)
    cfg = _config(tmp_path, tool, eval={
        'output_dir': str(tmp_path), 'metrics': [], 'prompt_limit': 1,
        'random_prompt': True, 'selected_prompts': [' second ', 'first', 'second'],
        'custom_prompt': custom_prompt,
    })
    report = AIGCBackendManager(cfg.model_dump()).run()
    expected = [custom_prompt] if custom_prompt else ['second', 'first']
    assert calls == expected
    assert [sample['prompt'] for sample in report['per_sample']] == expected
    assert json.loads((tmp_path / 'results.json').read_text()) == report


@pytest.mark.parametrize('prompts', [[], [''], ['one', '  ']])
def test_selected_prompts_reject_empty_text(tmp_path, prompts):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        _config(tmp_path, 'txt2img', eval={'selected_prompts': prompts})


def _metric(monkeypatch, callback):
    from types import ModuleType
    clip = ModuleType('evalscope.backend.aigc_eval.metrics.clip_score')
    clip.compute_clip_score = callback
    clip.CLIP_SCORE_META = {'scale': 'cosine (0~1)'}
    monkeypatch.setitem(sys.modules, clip.__name__, clip)


def test_txt2img_failed_score_keeps_image_and_unscored_report(tmp_path, monkeypatch):
    from evalscope.backend.aigc_eval.models.txt2img import Txt2ImgModel
    monkeypatch.setattr(Txt2ImgModel, 'load', lambda self: None)
    monkeypatch.setattr(Txt2ImgModel, 'generate', lambda *a, **k: [Image.new('RGB', (8, 8))])
    _metric(monkeypatch, Mock(side_effect=RuntimeError('weights missing')))
    cfg = _config(tmp_path, 'txt2img')
    report = AIGCBackendManager(cfg.model_dump()).run()
    assert (tmp_path / report['per_sample'][0]['image_path']).is_file()
    assert json.loads((tmp_path / 'results.json').read_text()) == report
    assert 'clip_score_mean' not in report['metrics']
    assert report['metrics']['clip_score_valid_samples'] == 0
    assert report['metrics']['clip_score_failed_samples'] == 1
    assert report['per_sample'][0]['metric_errors']['clip_score']


def test_txt2img_partial_scoring_only_averages_valid_results(tmp_path, monkeypatch):
    from evalscope.backend.aigc_eval.models.txt2img import Txt2ImgModel
    monkeypatch.setattr(Txt2ImgModel, 'load', lambda self: None)
    monkeypatch.setattr(Txt2ImgModel, 'generate', lambda *a, **k: [Image.new('RGB', (8, 8))])
    from evalscope.backend.aigc_eval.datasets import prompt_loader
    monkeypatch.setattr(prompt_loader, 'load_prompts', lambda *a, **k: ['one', 'two'])
    score = Mock(side_effect=[[0.4], RuntimeError('bad weights')])
    _metric(monkeypatch, score)
    cfg = _config(tmp_path, 'txt2img', eval={'output_dir': str(tmp_path), 'prompt_limit': 2, 'metrics': ['clip_score']})
    report = AIGCBackendManager(cfg.model_dump()).run()
    assert len(report['per_sample']) == 2
    assert report['metrics']['clip_score_mean'] == pytest.approx(0.4)
    assert report['metrics']['clip_score_valid_samples'] == 1
    assert report['metrics']['clip_score_failed_samples'] == 1
    assert 'clip_score' not in report['per_sample'][1]


def test_video_no_frames_preserves_video_and_reports_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(Txt2VideoModel, 'load', lambda self: None)
    video = tmp_path / 'source.mp4'
    video.write_bytes(b'fake-video')
    monkeypatch.setattr(Txt2VideoModel, 'generate', lambda *a, **k: [{'video_path': str(video), 'frames': []}])
    _metric(monkeypatch, Mock())
    cfg = _config(tmp_path, 'txt2video')
    report = AIGCBackendManager(cfg.model_dump()).run()
    assert (tmp_path / report['per_sample'][0]['video_path']).is_file()
    assert report['per_sample'][0]['clip_score_frame_count'] == 0
    assert report['per_sample'][0]['metric_errors']['clip_score']
    assert 'clip_score_mean' not in report['metrics']
    assert report['metrics']['clip_score_failed_samples'] == 1
    assert json.loads((tmp_path / 'results.json').read_text()) == report


def test_video_scores_four_frames_spread_across_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(Txt2VideoModel, 'load', lambda self: None)
    frames = [Image.new('RGB', (4, 4)) for _ in range(4)]
    monkeypatch.setattr(Txt2VideoModel, 'generate', lambda *a, **k: [{'video_path': None, 'frames': frames}])
    metric = Mock(return_value=[0.1, 0.2, 0.3, 0.4])
    _metric(monkeypatch, metric)
    cfg = _config(tmp_path, 'txt2video')
    report = AIGCBackendManager(cfg.model_dump()).run()
    assert metric.call_args.args[0] == frames
    assert report['per_sample'][0]['clip_score_frame_count'] == 4
    assert report['metrics']['clip_score_mean'] == pytest.approx(0.25)


def test_decoder_samples_full_video_timeline(tmp_path, monkeypatch):
    import types
    positions = []

    class Capture:
        def isOpened(self): return True
        def get(self, _): return 40
        def set(self, _, i): positions.append(i)
        def read(self):
            import numpy as np
            return True, np.zeros((2, 2, 3), dtype='uint8')
        def release(self): pass

    cv2 = types.SimpleNamespace(CAP_PROP_FRAME_COUNT=7, CAP_PROP_POS_FRAMES=1, COLOR_BGR2RGB=2,
                                VideoCapture=lambda _: Capture(), cvtColor=lambda x, _: x)
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    model = Txt2VideoModel({'model_name_or_path': 'm'})
    assert len(model._extract_frames(tmp_path / 'video.mp4', max_frames=4)) == 4
    assert positions == [0, 13, 26, 39]


def test_local_txt2video_fails_before_loading_model():
    model = Txt2VideoModel({'model_name_or_path': 'svd'})
    with pytest.raises(ValueError, match='本地文生视频暂不支持'):
        model.load()


def test_local_img2img_strength_is_forwarded_and_api_rejects_it(tmp_path):
    local = AIGCToolConfig.model_validate({'tool': 'img2img', 'model': {'model_name_or_path': 'm'},
                                            'generate': {'strength': 0.35}})
    assert local.generate.strength == pytest.approx(0.35)
    with pytest.raises(ValueError, match='API 图生图不支持 strength'):
        AIGCToolConfig.model_validate({'tool': 'img2img',
            'model': {'model_name_or_path': 'm', 'api_base': 'https://example.test/v1'},
            'generate': {'strength': 0.35}})
    with pytest.raises(ValueError):
        AIGCToolConfig.model_validate({'tool': 'img2img', 'model': {'model_name_or_path': 'm'},
                                        'generate': {'strength': 1.5}})
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(Generator=lambda **kwargs: SimpleNamespace(manual_seed=lambda seed: seed)))
    model = Img2ImgModel({'model_name_or_path': 'm'})
    model.pipe = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', (4, 4))]))
    model.generate(['edit'], reference_images=[Image.new('RGB', (4, 4))],
                   width=4, height=4, strength=0.35)
    assert model.pipe.call_args.kwargs['strength'] == pytest.approx(0.35)
    monkeypatch.undo()
