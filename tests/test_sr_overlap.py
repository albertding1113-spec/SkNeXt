"""Exercise SR tiling with lightweight models and real tensor inference."""
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence
import unittest
from unittest.mock import patch

import numpy as np
import torch
from yacs.config import CfgNode
from sknext.data.inference_region import select_inference_region


class SROverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'sknext/run/restoration_workflow.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = {'sr_infer_geometry', '_overlap_voxels', 'crop_padded',
                 'normalize_intensity', 'image_intensity_range', 'reader_intensity_range'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RestorationWorkflow')
        nodes += [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '_predict_sr_block']
        cls.ns = dict(np=np, torch=torch, Sequence=Sequence, log_message=lambda message: None)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), cls.ns)

    def runner(self, size, overlap, padding, scale=1):
        cfg = CfgNode({'DATA': {'PATCH_SIZE': (*size, 1), 'INFER': {
            'CHANNEL': [0], 'OVERLAP': overlap, 'PADDING': padding,
            'BLOCK_FACTOR': (3,3,3), 'BLOCK_CENTRAL_FACTOR': (1,1,1)}},
            'SR': {'OUTPUT_CLIP': False}})
        return SimpleNamespace(cfg=cfg, ch=1, scale=scale, patch=size, device=torch.device('cpu'))

    def predict(self, runner, raw, model, start=None, stop=None, batch=3, bounds=(0., 1.)):
        geometry = self.ns['sr_infer_geometry'](runner.cfg)
        with patch('sknext.utils.parallel.resolve_inference_batch', return_value=batch):
            return self.ns['_predict_sr_block'](runner, model, raw,
                start if start is not None else (0,0,0),
                stop if stop is not None else raw.shape[1:], bounds, geometry)

    def test_reflects_raw_integer_inputs_per_patch_before_normalization(self):
        runner = self.runner((1,1,4), (0,0,0), (0,0,0))
        runner.cfg.INFER = CfgNode({'ZERO_FILL_MODE': 'reflect', 'MASK_ZERO_OUTPUT': False})
        raw = np.array([0, 2, 3, 0, 0, 0, 0, 0], dtype=np.uint16).reshape(1,1,1,-1)
        result = self.predict(runner, raw, lambda x: x, bounds=(0., 4.))
        np.testing.assert_allclose(result.ravel(), [.75, .5, .75, .5, 0., 0., 0., 0.])

    def test_zero_output_mask_tracks_each_channel_in_a_scaled_partial_block(self):
        runner = self.runner((2, 4, 4), (0, .25, .25), (0, 0, 0), scale=2)
        runner.cfg.DATA.INFER.CHANNEL = [1, 0]
        runner.ch = 2
        raw = np.ones((2, 3, 6, 8), dtype=np.uint8)
        raw[0, :, :, 2:4] = 0
        raw[1, 1:, 2:4, :] = 0
        model = lambda x: torch.ones_like(x).repeat_interleave(2, -2).repeat_interleave(2, -1)
        expected = raw[::-1, 1:3, 1:6, 2:8].repeat(2, -2).repeat(2, -1)
        for mode in ('reflect', 'percentile'):
            runner.cfg.INFER = CfgNode({'ZERO_FILL_MODE': mode})
            result = self.predict(runner, raw, model, start=(1, 1, 2), stop=(3, 6, 8))
            np.testing.assert_array_equal(result, expected)

    def test_identity_preserved_with_padding_scales_and_partial_blocks(self):
        raw = np.linspace(0, 1, 5*9*11, dtype=np.float32).reshape(1,5,9,11)
        for scale in (1, 2, 4):
            for padding in ((0,0,0), (1,1,1)):
                for overlap in ((0,0,0), (.25,.25,.25)):
                    runner = self.runner((4,8,8), overlap, padding, scale)
                    model = lambda x: x.repeat_interleave(scale, -2).repeat_interleave(scale, -1)
                    for start, stop in (((0,0,0), (5,9,11)), ((2,3,4), (5,8,10))):
                        result = self.predict(runner, raw, model, start, stop)
                        expected = raw[:, start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]
                        expected = expected.repeat(scale, -2).repeat(scale, -1)
                        np.testing.assert_allclose(result, expected, atol=2e-7)

    def test_disagreeing_predictions_are_blended_not_overwritten(self):
        raw = np.zeros((1,1,1,14), dtype=np.float32)
        runner = self.runner((1,1,8), (0,0,.25), (0,0,0))
        model = lambda x: torch.arange(8, dtype=x.dtype).reshape(1,1,1,1,8).expand_as(x)
        for batch in (1, 3):
            result = self.predict(runner, raw, model, batch=batch)
            np.testing.assert_allclose(result[0,0,0,6:8], [4., 3.], atol=1e-6)
            self.assertTrue(np.isfinite(result).all())

    def test_crop_limits_sr_range_scan_and_scales_only_selected_voxels(self):
        raw = np.linspace(0, 1, 6*9*11, dtype=np.float32).reshape(1, 6, 9, 11)
        region = select_inference_region(raw, [[2, 5], [3, 7], [4, 10]])
        expected = raw[:, 2:5, 3:7, 4:10]
        lo, hi = self.ns['reader_intensity_range'](region, [0], (2, 3, 4), [])
        self.assertEqual((lo, hi), (expected.min(), expected.max()))
        runner = self.runner((2, 4, 4), (0, .25, .25), (0, 0, 0), scale=2)
        model = lambda x: x.repeat_interleave(2, -2).repeat_interleave(2, -1)
        np.testing.assert_allclose(self.predict(runner, region, model),
                                   expected.repeat(2, -2).repeat(2, -1), atol=2e-7)

    def test_invalid_overlap_rejected(self):
        for overlap in ((-1,0,0), (1,0,0), (float('nan'),0,0), (.5,0,0)):
            runner = self.runner((4,8,8), overlap, (1,1,1))
            with self.assertRaises(ValueError):
                self.ns['sr_infer_geometry'](runner.cfg)

    def test_oom_retries_preserve_blended_output(self):
        raw = np.linspace(0, 1, 5*9*11, dtype=np.float32).reshape(1,5,9,11)
        runner = self.runner((2,4,4), (.25,.25,.25), (0,0,0))
        runner.cfg.INFER = CfgNode({'AUTO_BATCH_SIZE': True})

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []
                self._sknext_inference_batch = ('key', 10)

            def forward(self, x):
                self.calls.append(len(x))
                if len(x) > 6:
                    raise torch.cuda.OutOfMemoryError('simulated OOM')
                return {'pred': x}

        model = Model()
        with patch('torch.cuda.empty_cache'):
            result = self.predict(runner, raw, model, batch=10)
        np.testing.assert_allclose(result, raw, atol=2e-7)
        self.assertEqual(model.calls[:3], [10, 8, 6])
        self.assertEqual(model._sknext_inference_batch, ('key', 6))


if __name__ == '__main__':
    unittest.main()
