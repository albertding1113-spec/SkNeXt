"""Test conversion decisions without importing the GPU workflow dependencies."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from sknext.utils.patch_cache import (MANIFEST_NAME, patch_manifest,
                                      patch_store_matches, write_patch_manifest)


class PatchStoreReuseTests(unittest.TestCase):
    def test_manifest_tracks_membership_and_mtime(self):
        import os
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / 'a.tif', root / 'b.tif'
            a.write_bytes(b'a')
            b.write_bytes(b'b')
            original = patch_manifest([a], {'instance': [b]})
            write_patch_manifest(root, original)
            self.assertTrue(patch_store_matches(root, original))
            self.assertFalse(patch_store_matches(root, patch_manifest([a, b], {'instance': [b]})))
            self.assertFalse(patch_store_matches(root, patch_manifest([], {'instance': [b]})))
            stat = a.stat()
            os.utime(a, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
            self.assertFalse(patch_store_matches(root, patch_manifest([a], {'instance': [b]})))

    def test_array_settings_are_json_normalized(self):
        class ArraySetting:
            def tolist(self):
                return [0, 8, 8]
        self.assertEqual(patch_manifest([], {}, overlap=ArraySetting()),
                         patch_manifest([], {}, overlap=(0, 8, 8)))

    def test_sr_reuse_validates_before_conversion(self):
        source = Path(__file__).resolve().parents[1] / 'sknext/run/restoration_workflow.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {'validate_sr_patch_store', 'make_sr_patch_store'}]
        cfg = SimpleNamespace(
            TRAIN=SimpleNamespace(REUSE_PATCH_STORES=True),
            DATA=SimpleNamespace(PATCH_SIZE=[2, 4, 4, 1],
                                 TRAIN=SimpleNamespace(PATH='', GT_PATH='', OVERLAP=[0, 0, 0])),
            SR=SimpleNamespace(UPSAMPLE=2, RAW_RANGE=[], GT_RANGE=[], RESCALE_GT=False))
        class Root(dict):
            attrs = {'sknext': dict(task='SR', normalization='per_image_minmax_v1',
                                    raw_range=[], gt_range=[])}
        root = Root(raw=SimpleNamespace(shape=(3, 1, 2, 4, 4)),
                    label=SimpleNamespace(shape=(3, 1, 2, 8, 8)))
        ns = dict(Path=Path, validate_sr=lambda cfg: 2, log_message=Mock(),
                  MANIFEST_NAME=MANIFEST_NAME, patch_manifest=patch_manifest,
                  patch_store_matches=patch_store_matches, write_patch_manifest=write_patch_manifest,
                  _overlap_voxels=lambda overlap, patch: tuple(overlap),
                  zarr=SimpleNamespace(open_group=Mock(return_value=root)))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), ns)
        with TemporaryDirectory() as tmp:
            source_tif = Path(tmp) / 'source.tif'
            source_tif.write_bytes(b'original')
            path = Path(tmp) / 'patches.zarr'
            path.mkdir()
            ns['pair_sr_tiffs'] = lambda *args: [(source_tif, source_tif)]
            manifest = patch_manifest(
                [source_tif], {'SR': [source_tif]}, task='SR', patch_size=(2, 4, 4),
                channels=1, overlap=(0, 0, 0), scale=2, rescale_gt=False,
                raw_range=[], gt_range=[], normalization='per_image_minmax_v1')
            write_patch_manifest(path, manifest)
            self.assertEqual(ns['make_sr_patch_store'](cfg, 'TRAIN', path), path)
            root['label'].shape = (2, 1, 2, 8, 8)
            with self.assertRaisesRegex(ValueError, 'invalid paired NCZYX'):
                ns['make_sr_patch_store'](cfg, 'TRAIN', path)
            del root['label']
            with self.assertRaisesRegex(ValueError, 'REUSE_PATCH_STORES: False'):
                ns['make_sr_patch_store'](cfg, 'TRAIN', path)
            # Stale/legacy caches reach conversion instead of validation/reuse.
            for change in ('source', 'scale', 'range', 'legacy', 'disabled'):
                with self.subTest(change=change):
                    path.mkdir(exist_ok=True)
                    source_tif.write_bytes(b'original')
                    cfg.SR.UPSAMPLE = 2
                    cfg.SR.RAW_RANGE = []
                    cfg.TRAIN.REUSE_PATCH_STORES = True
                    ns['validate_sr'] = lambda cfg: cfg.SR.UPSAMPLE
                    manifest = patch_manifest([source_tif], {'SR': [source_tif]},
                                              **manifest['settings'])
                    write_patch_manifest(path, manifest)
                    if change == 'source':
                        source_tif.write_bytes(b'changed source')
                    elif change == 'scale':
                        cfg.SR.UPSAMPLE = 4
                    elif change == 'range':
                        cfg.SR.RAW_RANGE = [0, 100]
                    elif change == 'legacy':
                        (path / MANIFEST_NAME).unlink()
                    else:
                        cfg.TRAIN.REUSE_PATCH_STORES = False
                    ns['zarr'].open_group = Mock(side_effect=RuntimeError('conversion started'))
                    with self.assertRaisesRegex(RuntimeError, 'conversion started'):
                        ns['make_sr_patch_store'](cfg, 'TRAIN', path)
                    self.assertEqual(ns['zarr'].open_group.call_args.kwargs['mode'], 'w')
                    self.assertFalse((path / MANIFEST_NAME).exists())

    def test_semantic_conversion_policy(self):
        source = Path(__file__).resolve().parents[1] / 'sknext/run/semantic_workflow.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        method = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'prepare_patch_data')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('TRAIN', 'VAL'):
                (root / name).write_bytes(b'raw')
                (root / (name + '_gt')).write_bytes(b'label')
            cfg = {'TRAIN.REUSE_PATCH_STORES': True, 'DATA.PATCH_SIZE': [8, 8, 8, 1]}
            convert = Mock(side_effect=lambda *args, **kwargs: args[2].mkdir(exist_ok=True))
            ns = dict(Path=Path, log_message=Mock(),
                      cfgget=lambda cfg, key, default=None: cfg.get(key, default),
                      _pair_training_files=lambda cfg, part, names:
                          ([root / part], {'S.cell': [root / (part + '_gt')]}, root),
                      _dataset_path=lambda raw, part: root / (part + '.zarr'),
                      overlap_voxels=lambda cfg, part: (0, 0, 0),
                      normalize_options=lambda cfg: {}, tif_list_to_zarr=convert)
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), ns)
            def prepare():
                convert.reset_mock()
                for part in ('TRAIN', 'VAL'):
                    ns['prepare_patch_data'](cfg, part, ['S.cell'])
                return [c.args[2].name for c in convert.call_args_list]
            self.assertEqual(prepare(), ['TRAIN.zarr', 'VAL.zarr'])
            self.assertEqual(prepare(), [])
            (root / 'VAL_gt').write_bytes(b'new validation labels')
            self.assertEqual(prepare(), ['VAL.zarr'])
            (root / 'TRAIN').write_bytes(b'new training data')
            self.assertEqual(prepare(), ['TRAIN.zarr'])
            cfg['DATA.PATCH_SIZE'] = [16, 16, 16, 1]
            self.assertEqual(prepare(), ['TRAIN.zarr', 'VAL.zarr'])
            (root / 'TRAIN.zarr' / MANIFEST_NAME).unlink()
            self.assertEqual(prepare(), ['TRAIN.zarr'])
            cfg['TRAIN.REUSE_PATCH_STORES'] = False
            self.assertEqual(prepare(), ['TRAIN.zarr', 'VAL.zarr'])
            convert.side_effect = RuntimeError('conversion failed')
            with self.assertRaisesRegex(RuntimeError, 'conversion failed'):
                prepare()
            self.assertFalse((root / 'TRAIN.zarr' / MANIFEST_NAME).exists())

    def test_conversion_policy(self):
        source = Path(__file__).resolve().parents[1] / 'sknext/run/networkflow.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'Segmentation_Workflow')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'save_patch_as_zarr')
        for reuse, existing, expected in (
            (True, ('train', 'val'), []),
            (True, ('train',), ['val']),
            (True, ('val',), ['train']),
            (True, (), ['train', 'val']),
            (False, ('train', 'val'), ['train', 'val']),
        ):
            with self.subTest(reuse=reuse, existing=existing), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for split in existing:
                    store = root / f'{split}.ome.zarr'
                    store.mkdir()
                    (store / 'sentinel').write_text('unchanged')
                convert = Mock(side_effect=lambda *args, **kwargs: args[2].mkdir(exist_ok=True))
                ns = dict(Path=Path, time_str=lambda: '',
                          MANIFEST_NAME=MANIFEST_NAME, patch_manifest=patch_manifest,
                          patch_store_matches=patch_store_matches,
                          write_patch_manifest=write_patch_manifest,
                          get_cfg_value=lambda cfg, key, default: cfg.get(key, default),
                          get_tif_path_in_folder=lambda path: [path],
                          get_tif_path_dict_in_folder=lambda path, channels: {'F': [path]},
                          pair_raw_and_label_tiffs=lambda raw, labels: (raw, labels),
                          tif_list_to_zarr=convert)
                exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), ns)
                runner = SimpleNamespace(
                    cfg={'TRAIN.REUSE_PATCH_STORES': True} if reuse else {},
                    train_path=root / 'train_raw', val_path=root / 'val_raw',
                    train_gt_path=root / 'train_gt', val_gt_path=root / 'val_gt',
                    channels=['F'], patch_size=(8, 8, 8),
                    train_overlap=0, val_overlap=0, train_padding=True, val_padding=True,
                    preprocess_dict={}, channels_extra_opts={}, filter_dict={'enabled': True})
                for name in ('train_raw', 'val_raw', 'train_gt', 'val_gt'):
                    (root / name).write_bytes(b'source')
                # Populate completion records for existing, compatible stores.
                for split in existing:
                    manifest = patch_manifest(
                        [getattr(runner, f'{split}_path')],
                        {'F': [getattr(runner, f'{split}_gt_path')]},
                        patch_size=runner.patch_size, overlap=0, padding=True,
                        preprocess={}, channels=['F'], channel_options={},
                        filter=runner.filter_dict if split == 'train' else None,
                        normalize_per_patch=True)
                    write_patch_manifest(root / f'{split}.ome.zarr', manifest)
                ns['save_patch_as_zarr'](runner)
                self.assertEqual([c.args[2].name for c in convert.call_args_list],
                                 [f'{split}.ome.zarr' for split in expected])
                for call, split in zip(convert.call_args_list, expected):
                    self.assertEqual(call.kwargs['filter_dict'],
                                     runner.filter_dict if split == 'train' else None)
                    self.assertTrue(call.kwargs['normalize_per_patch'])
                for split in existing:
                    self.assertEqual((root / f'{split}.ome.zarr/sentinel').read_text(), 'unchanged')

                runner.cfg['TRAIN.REUSE_PATCH_STORES'] = True
                convert.reset_mock()
                runner.train_gt_path.write_bytes(b'updated labels')
                ns['save_patch_as_zarr'](runner)
                self.assertEqual([c.args[2].name for c in convert.call_args_list], ['train.ome.zarr'])
                convert.reset_mock()
                runner.val_path.write_bytes(b'updated validation')
                ns['save_patch_as_zarr'](runner)
                self.assertEqual([c.args[2].name for c in convert.call_args_list], ['val.ome.zarr'])
                convert.reset_mock()
                runner.patch_size = (16, 16, 16)
                ns['save_patch_as_zarr'](runner)
                self.assertEqual(convert.call_count, 2)
                convert.reset_mock()
                (root / 'train.ome.zarr' / MANIFEST_NAME).write_text('invalid')
                convert.side_effect = RuntimeError('interrupted conversion')
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    ns['save_patch_as_zarr'](runner)
                self.assertFalse((root / 'train.ome.zarr' / MANIFEST_NAME).exists())


if __name__ == '__main__':
    unittest.main()
