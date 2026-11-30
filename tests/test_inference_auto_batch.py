"""Inference probe behavior and workflow routing without requiring CUDA."""
from contextlib import ExitStack
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sknext.utils.auto_batch import determine_inference_batch_size, _inference_trial
from sknext.utils.parallel import resolve_inference_batch, predict_inference_batches


class InferenceAutoBatchTests(unittest.TestCase):
    def test_segmentation_oom_retries_before_blending(self):
        source = Path(__file__).resolve().parents[1] / 'sknext/run/networkflow.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == 'Segmentation_Workflow')
        node = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                    and n.name == '_infer_one_batch')
        ns = dict(np=np, torch=torch, preprocess_img=lambda x, cfg: x)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), ns)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []
                self._sknext_inference_batch = ('key', 10)

            def forward(self, x):
                self.calls.append(len(x))
                if len(x) > 6:
                    raise torch.cuda.OutOfMemoryError('simulated OOM')
                return x

        model = Model()
        runner = SimpleNamespace(model=model, cfg={'INFER': {'AUTO_BATCH_SIZE': True}},
                                 device=torch.device('cpu'), patch_size=(1, 1, 1, 1),
                                 preprocess_dict={})
        coords = [np.array([[0, 1], [0, 1], [i, i + 1]]) for i in range(10)]
        raw = np.arange(10, dtype=np.float32).reshape(1, 1, 1, 10)
        with torch.inference_mode(), patch('torch.cuda.empty_cache'):
            result, weights = ns['_infer_one_batch'](
                runner, np.zeros_like(raw), np.zeros(raw.shape[1:], dtype=np.float32),
                raw, coords, [np.zeros((3, 2), dtype=int)] * 10)
        np.testing.assert_allclose(result, torch.sigmoid(torch.from_numpy(raw)).numpy())
        np.testing.assert_array_equal(weights, np.ones(raw.shape[1:]))
        self.assertEqual([n for n in model.calls if n > 1], [10, 8, 6, 4])
        self.assertEqual(model._sknext_inference_batch, ('key', 6))

    def test_shared_runtime_retry_preserves_order_and_caches_reduced_batch(self):
        model = torch.nn.Identity()
        model._sknext_inference_batch = ('key', 10)
        inputs = np.arange(23).reshape(-1, 1)
        calls = []

        def predict(values):
            calls.append(len(values))
            if len(values) > 6:
                raise torch.cuda.OutOfMemoryError('simulated OOM')
            return values * 2

        cfg = {'INFER': {'AUTO_BATCH_SIZE': True}}
        with patch('torch.cuda.empty_cache'):
            result = predict_inference_batches(model, cfg, 'cpu', inputs, predict)
            np.testing.assert_array_equal(result, inputs * 2)
            self.assertEqual([n for n in calls if n > 1], [10, 8, 6, 6, 6, 5])
            self.assertEqual(model._sknext_inference_batch, ('key', 6))
            calls.clear()
            predict_inference_batches(model, cfg, 'cpu', inputs, predict)
            self.assertEqual(calls, [6, 6, 6, 5])

    def test_silent_wrong_slot_is_retried_and_partial_batch_is_verified(self):
        model = torch.nn.Identity()
        model._sknext_inference_batch = ('key', 96)
        cfg = {'INFER': {'AUTO_BATCH_SIZE': True}}
        inputs = np.linspace(0, 1, 132, dtype=np.float32)[:, None]
        calls = []

        def predict(patches):
            size = len(patches)
            calls.append(size)
            result = patches.copy()
            if size > 64:
                result[64:] = 0.4872693
            elif size == 12:
                # An intermediate slot fails for this shorter execution shape.
                result[3] = 0.125
            return result

        with patch('torch.cuda.empty_cache'):
            result = predict_inference_batches(model, cfg, 'cpu', inputs, predict)
        np.testing.assert_array_equal(result, inputs)
        self.assertEqual(model._sknext_inference_batch[1], 60)
        self.assertEqual(model._sknext_batch_limits[12], 9)
        calls.clear()
        np.testing.assert_array_equal(predict_inference_batches(model, cfg, 'cpu', inputs, predict), inputs)
        self.assertEqual(calls, [60, 60, 9, 3])

    def test_shared_retry_propagates_manual_single_patch_and_other_errors(self):
        model = torch.nn.Identity()
        for cfg, size, error in (
            ({}, 10, torch.cuda.OutOfMemoryError),
            ({'INFER': {'AUTO_BATCH_SIZE': True}}, 1, torch.cuda.OutOfMemoryError),
            ({'INFER': {'AUTO_BATCH_SIZE': True}}, 10, RuntimeError),
        ):
            with self.subTest(size=size, cfg=cfg, error=error):
                with self.assertRaises(error), patch('torch.cuda.empty_cache') as clear:
                    predict_inference_batches(model, cfg, 'cpu', np.zeros((size, 1)),
                                              lambda values: (_ for _ in ()).throw(error('test')))
                clear.assert_not_called()

    def test_healthy_large_batch_is_cached_per_model(self):
        cfg = {'INFER': {'AUTO_BATCH_SIZE': True}}
        patches = np.linspace(0, 1, 96)[:, None]
        for worker in (torch.nn.Identity(), torch.nn.Identity()):
            worker._sknext_inference_batch = ('key', 96)
            calls = []

            def predict(batch):
                calls.append(len(batch))
                return batch.copy()

            result = predict_inference_batches(worker, cfg, 'cpu', patches, predict)
            np.testing.assert_array_equal(result, patches)
            self.assertEqual(calls, [96] + [1] * 96)
            calls.clear()
            predict_inference_batches(worker, cfg, 'cpu', patches, predict)
            self.assertEqual(calls, [96])

    def test_semantic_runtime_oom_retries_without_losing_or_double_blending_patches(self):
        source = Path(__file__).resolve().parents[1] / 'sknext/run/semantic_workflow.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        names = {'_predict_block', '_semantic_batch_probabilities', '_prediction_model_result', '_window'}
        ns = dict(np=np, torch=torch,
                  spatial_patch=lambda cfg: (1, 1, 1),
                  overlap_voxels=lambda *args: (0, 0, 0),
                  patch_coordinates_iter=lambda *args: [((0, 1), (0, 1), (i, i + 1)) for i in range(7)],
                  normalize_options=lambda cfg: {},
                  cfgget=lambda cfg, key, default: cfg.get(key, default),
                  reflect_padding_img=lambda raw, size: raw,
                  preprocess_img=lambda raw, norm: raw,
                  log_message=lambda *args, **kwargs: None)
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                                     and n.name in names], type_ignores=[]), str(source), 'exec'), ns)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.limit = 2

            def forward(self, x):
                self.calls.append(len(x))
                if len(x) > self.limit:
                    raise torch.cuda.OutOfMemoryError('simulated runtime OOM')
                return x

        model = Model()
        model._sknext_inference_batch = ('key', 4)
        raw = np.arange(7, dtype=np.float32).reshape(1, 1, 1, 7)
        cfg = {'INFER': {'AUTO_BATCH_SIZE': True}}
        with patch('sknext.utils.parallel.resolve_inference_batch',
                   side_effect=lambda *args, **kwargs: model._sknext_inference_batch[1]), \
                patch('torch.cuda.empty_cache'):
            result = ns['_predict_block'](model, raw, cfg, torch.device('cpu'), ['a'], False)
            np.testing.assert_allclose(result, torch.sigmoid(torch.from_numpy(raw)).numpy()
                                       * (raw != 0), rtol=1e-6)
            self.assertEqual(model.calls, [3, 2, 1, 1, 1, 2, 1])
            self.assertEqual(model._sknext_inference_batch, ('key', 2))
            model.calls.clear()
            ns['_predict_block'](model, raw, cfg, torch.device('cpu'), ['a'], False)
            self.assertEqual(model.calls, [1, 2, 2, 1])
            model.limit = 0
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                ns['_predict_block'](model, raw, cfg, torch.device('cpu'), ['a'], False)
            model._sknext_inference_batch = ('key', 4)
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                ns['_predict_block'](model, raw, {}, torch.device('cpu'), ['a'], False)

    def test_forward_only_for_every_workflow(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                assert not torch.is_grad_enabled()
                return {'pred': x * 2}
        for workflow in ('semantic', 'segmentation', 'restoration'):
            with self.subTest(workflow=workflow):
                _inference_trial(Model(), (1, 2, 3, 4), 2, torch.device('cpu'), workflow, False)

    def test_manual_and_cached_auto_batches_for_every_workflow(self):
        for workflow in ('semantic', 'segmentation', 'restoration'):
            model = torch.nn.Identity()
            cfg = {'DATA': {'PATCH_SIZE': [2, 3, 4, 1]},
                   'TRAIN': {'BATCH_SIZE': 3}, 'INFER': {'BATCH_SIZE': 2}}
            self.assertEqual(resolve_inference_batch(model, cfg, torch.device('cpu'), workflow), 2)
            cfg['INFER']['AUTO_BATCH_SIZE'] = True
            with patch('sknext.utils.auto_batch.determine_inference_batch_size', return_value=7) as probe:
                for _ in range(2):
                    self.assertEqual(resolve_inference_batch(model, cfg, torch.device('cuda'), workflow), 7)
                probe.assert_called_once()
                self.assertEqual(probe.call_args.args[1], (1, 2, 3, 4))
                self.assertEqual(probe.call_args.kwargs['workflow'], workflow)
            self.assertEqual(cfg['TRAIN']['BATCH_SIZE'], 3)

    def test_search_checks_all_devices_and_recovers_oom(self):
        model = torch.nn.Identity()
        model.device_ids = [0, 1]
        peak = [0]
        def trial(model, shape, batch, device, workflow, amp):
            self.assertFalse(model.training)
            if batch > 12:
                raise torch.cuda.OutOfMemoryError('test')
            peak[0] = batch // 2 * 100
        fork = torch.random.fork_rng
        with ExitStack() as stack:
            stack.enter_context(patch('torch.cuda.get_device_name', return_value='test GPU'))
            for name in ('empty_cache', 'reset_peak_memory_stats', 'synchronize'):
                stack.enter_context(patch('torch.cuda.' + name))
            stack.enter_context(patch('torch.cuda.memory_allocated', return_value=0))
            stack.enter_context(patch('torch.cuda.mem_get_info',
                                     side_effect=lambda gpu: (1000 if gpu == 0 else 500, 1000)))
            stack.enter_context(patch('torch.cuda.max_memory_allocated', side_effect=lambda gpu: peak[0]))
            stack.enter_context(patch('torch.random.fork_rng', side_effect=lambda devices: fork(devices=[])))
            stack.enter_context(patch('sknext.utils.auto_batch._inference_trial', side_effect=trial))
            batch = determine_inference_batch_size(model, (1, 2, 3, 4), torch.device('cuda', 0),
                                                  workflow='restoration', maximum=16, memory_fraction=0.8)
        self.assertEqual(batch, 8)
        self.assertTrue(model.training)

    def test_cpu_auto_request_is_actionable(self):
        with self.assertRaisesRegex(ValueError, 'INFER.AUTO_BATCH_SIZE requires CUDA'):
            determine_inference_batch_size(torch.nn.Identity(), (1, 2, 3, 4),
                                           torch.device('cpu'), workflow='semantic')


if __name__ == '__main__':
    unittest.main()
