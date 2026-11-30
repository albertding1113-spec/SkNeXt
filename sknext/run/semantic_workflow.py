"""Semantic-only 3D segmentation runner for SkNeXt.

Unified CLI (TASK.CHANNELS contains only S.<name>; mode comes from YAML)::

    sknext --config semantic_only.yaml --run_id 0 --gpu 0

Standalone CLI (also supported)::

    python -m sknext.run.semantic_workflow --config semantic_only.yaml --mode train --run_id 0
    python -m sknext.run.semantic_workflow --config semantic_only.yaml --mode infer --run_id 0

TASK.CHANNELS must exclusively contain S.<name> labels. Predictions are independent
sigmoid binary masks. No instance labels, skeletons, or watershed are used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import hashlib
from pathlib import Path

import numpy as np
import tifffile
import torch
import yaml

from sknext.data.data_loader import ZarrPatchLoader
from sknext.data.inference_region import select_inference_region
from sknext.data.datasetIO import (tif_list_to_zarr, IMSReader, ZarrIOManager,
                                   detect_path_type)
from sknext.data.imageIO import (get_tif_path_dict_in_folder,
                                 get_tif_path_in_folder, pair_raw_and_label_tiffs,
                                 patch_coordinates_iter)
from sknext.data.preprocessing import preprocess_img, reflect_padding_img
from sknext.model.unext_v2 import U_NeXt_V2
from sknext.utils.parallel import model_state_dict
from sknext.utils.execution import (prepare_once, make_loader, set_epoch, primary,
    reduce_sums, world_size, validation_model, NullWriter, training_rng_states)
from sknext.model.loss import instance_segmentation_loss
from sknext.model.scheduler import build_warmup_cosine_scheduler, build_onecycle_scheduler
from sknext.utils.checkpoint import (read_checkpoint, load_model_weights,
                                     restore_training_checkpoint, training_checkpoint_paths)
from sknext.utils.model_info import print_cuda_memory, print_model_parameters
from sknext.utils.progress import loss_log_steps, log_message
from sknext.utils.training_charts import TrainingLossChart
from sknext.utils.training_checks import check_finite


def cfgget(cfg: dict, path: str, default=None):
    obj = cfg
    for key in path.split('.'):
        if not isinstance(obj, dict) or key not in obj:
            return default
        obj = obj[key]
    return obj


def checked_semantic_names(cfg: dict) -> list[str]:
    names = list(cfgget(cfg, 'TASK.CHANNELS', []))
    if not names or any(not isinstance(n, str) or not n.startswith('S.') or len(n) < 3 for n in names):
        raise ValueError('Semantic-only runner requires TASK.CHANNELS: [S.ER, S.mito, ...]')
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate semantic channels: {names}')
    return names


def get_thresholds(cfg: dict, num_channels: int) -> np.ndarray:
    value = cfgget(cfg, 'INFER.THRESHOLD', 0.5)
    if isinstance(value, (float, int)):
        value = [value] * num_channels
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (num_channels,) or not np.isfinite(value).all() or np.any((value <= 0) | (value >= 1)):
        raise ValueError('INFER.THRESHOLD must be a number or one number per channel, all in (0,1)')
    return value


def spatial_patch(cfg: dict) -> tuple[int, int, int]:
    patch = cfgget(cfg, 'DATA.PATCH_SIZE', [32, 128, 128, 1])
    if len(patch) != 4 or min(patch) <= 0:
        raise ValueError('DATA.PATCH_SIZE must be four positive ZYXC integers')
    return tuple(map(int, patch[:3]))


def overlap_voxels(cfg: dict, part: str) -> tuple[int, int, int]:
    fraction = np.asarray(cfgget(cfg, f'DATA.{part}.OVERLAP', [0., 0.25, 0.25]), dtype=float)
    if fraction.shape != (3,) or np.any(fraction < 0) or np.any(fraction >= 1):
        raise ValueError('DATA.*.OVERLAP must be fractions in [0, 1), in ZYX order')
    values = np.rint(fraction * np.asarray(spatial_patch(cfg))).astype(int)
    if np.any(values >= spatial_patch(cfg)):
        raise ValueError('Overlap in voxels must be smaller than patch')
    return tuple(map(int, values))


def normalize_options(cfg: dict) -> dict:
    nc = cfgget(cfg, 'DATA.NORMALIZATION', {})
    if str(nc.get('SCOPE', 'patch')).lower() != 'patch':
        raise ValueError("DATA.NORMALIZATION.SCOPE must be 'patch' for consistent training/inference")
    pc = nc.get('PERC_CLIP', {})
    return {
        'perc_clip': bool(pc.get('ENABLE', False)),
        'perc_clip_range': [float(pc.get('LOWER_PERC', 1)), float(pc.get('UPPER_PERC', 99.8))],
        'normalization': bool(nc.get('ENABLE', True)),
        'norm_type': nc.get('TYPE', 'scale_range'),
    }


def make_model(cfg: dict, device: torch.device, *, parallel=True) -> torch.nn.Module:
    channels = checked_semantic_names(cfg)
    patch = cfgget(cfg, 'DATA.PATCH_SIZE', [32, 128, 128, 1])
    features = list(cfgget(cfg, 'MODEL.FEATURE_MAPS', [16,32,64,128,256]))
    layers = list(cfgget(cfg, 'MODEL.CONVNEXT_LAYERS', [2] * len(features)))
    zd = list(cfgget(cfg, 'MODEL.Z_DOWN', [1,1,2,2]))
    yxd = list(cfgget(cfg, 'MODEL.YX_DOWN', [2] * (len(features) - 1)))
    isotropy = cfgget(cfg, 'MODEL.ISOTROPY', True)
    if len(features) < 2 or len(layers) != len(features) or len(zd) != len(features)-1 or len(yxd) != len(features)-1:
        raise ValueError('MODEL.FEATURE_MAPS, CONVNEXT_LAYERS, Z_DOWN and YX_DOWN have inconsistent lengths')
    div = np.asarray((max(1, int(cfgget(cfg, 'MODEL.CONVNEXT_STEM_K_SIZE', 2))),) * 3, dtype=int)
    div[0] = max(int(zd[0]), int(div[0]))
    div *= np.prod(np.array([(z,y,y) for z,y in zip(zd,yxd)]), axis=0).astype(int)
    if np.any(np.asarray(patch[:3]) % div != 0):
        raise ValueError(f'Patch {patch[:3]} must be divisible by total downsample factors {div.tolist()}')
    model = U_NeXt_V2(
        image_shape=tuple(patch), feature_maps=features, cn_layers=layers,
        z_down=zd, yx_down=yxd, isotropy=isotropy,
        stem_k_size=int(cfgget(cfg, 'MODEL.CONVNEXT_STEM_K_SIZE', 2)),
        stochastic_depth_prob=float(cfgget(cfg, 'MODEL.CONVNEXT_SD_PROB', 0.1)),
        output_channels=[len(channels)], output_channel_info=['semantic'],
        separated_decoders=False, explicit_activations=False, contrast=False,
    )
    if not parallel:
        return model.to(device)
    from sknext.utils.parallel import parallel_model
    return parallel_model(model, device, cfgget(cfg, 'TRAIN.BATCH_SIZE', 1)
                          if cfgget(cfg, 'TRAIN.ENABLE', False) else None)


def checkpoint_path(cfg: dict, run_id: int) -> Path:
    override = cfgget(cfg, 'MODEL.CHECKPOINT', None)
    if override:
        return Path(override).expanduser()
    base = Path(cfgget(cfg, 'PATHS.RESULT_DIR.PATH', './result'))
    return base / 'results' / str(run_id) / 'checkpoints' / f'checkpoint_{run_id:02d}.pth'


def checkpoint_read_path(cfg: dict, run_id: int) -> Path:
    """Use a legacy input checkpoint without overwriting it during training."""
    path = cfgget(cfg, 'MODEL.CHECKPOINT_INPUT_PATH', '')
    return Path(path).expanduser() if path else checkpoint_path(cfg, run_id)


def load_model_checkpoint(model, cfg, run_id, device):
    """Restore weights from legacy semantic-only or ordinary PyTorch checkpoints."""
    path = checkpoint_read_path(cfg, run_id)
    state = read_checkpoint(path)
    report = load_model_weights(
        model, state,
        expected_architecture="U_NeXt_V2",
        expected_channels=checked_semantic_names(cfg),
        allow_partial=bool(cfgget(cfg, 'MODEL.CHECKPOINT_ALLOW_PARTIAL', False)))
    model.to(device)
    log_message(f"Loaded {report['loaded']} model tensors from {path} "
          f"(partial={report['partial']})", flush=True)
    return state


def _pair_training_files(cfg, part: str, names: list[str]):
    raw_path = Path(cfgget(cfg, f'DATA.{part}.PATH', ''))
    label_path = Path(cfgget(cfg, f'DATA.{part}.GT_PATH', ''))
    raw_files = get_tif_path_in_folder(raw_path)
    groups = get_tif_path_dict_in_folder(label_path, names)
    if not raw_files:
        raise ValueError(f'No raw TIFFs found in {raw_path}')
    raw_files, groups = pair_raw_and_label_tiffs(raw_files, groups)
    return raw_files, groups, raw_path


def _dataset_path(raw_dir: Path, part: str) -> Path:
    return raw_dir.parent / f'{part.lower()}_semantic_patches.zarr'


def prepare_patch_data(cfg: dict, part: str, names: list[str]) -> Path:
    from sknext.utils.patch_cache import (MANIFEST_NAME, patch_manifest,
                                          patch_store_matches, write_patch_manifest)
    files, groups, raw_dir = _pair_training_files(cfg, part, names)
    output = _dataset_path(raw_dir, part)
    filt = cfgget(cfg, 'DATA.TRAIN.FILTER', {}) if part == 'TRAIN' else {}
    fd = {
        'enable': bool(filt.get('ENABLE', False)),
        'props': list(filt.get('PROPS', [])),
        'values': list(filt.get('VALUES', [])),
        'signs': list(filt.get('SIGNS', [])),
    }
    channel_extra = cfgget(cfg, 'TASK.CHANNELS_EXTRA_OPTS', [{}])
    if isinstance(channel_extra, list):
        channel_extra = channel_extra[0] if channel_extra else {}
    manifest = patch_manifest(
        files, groups, task='semantic', patch_size=tuple(cfgget(cfg, 'DATA.PATCH_SIZE')),
        overlap=overlap_voxels(cfg, part),
        padding=tuple(cfgget(cfg, f'DATA.{part}.PADDING', [0,0,0])),
        preprocess=normalize_options(cfg), channels=names,
        channel_options=channel_extra, filter=fd, normalize_per_patch=True)
    if (cfgget(cfg, 'TRAIN.REUSE_PATCH_STORES', False) and output.is_dir()
            and patch_store_matches(output, manifest)):
        log_message(f'[SEMANTIC] {part}: reusing patches from {output}')
        return output
    log_message(f'[SEMANTIC] {part}: rebuilding patches (reuse disabled, missing store, '
                f'or changed/untracked inputs): {output}')
    (output / MANIFEST_NAME).unlink(missing_ok=True)
    tif_list_to_zarr(
        files, groups, output,
        patch_size=tuple(cfgget(cfg, 'DATA.PATCH_SIZE')),
        overlap=overlap_voxels(cfg, part),
        padding=tuple(cfgget(cfg, f'DATA.{part}.PADDING', [0,0,0])),
        preprocess_dict=normalize_options(cfg), channels=names,
        channel_extra_opts=channel_extra,
        filter_dict=fd, normalize_per_patch=True,
        conversion_workers=cfgget(cfg, 'DATA.CONVERSION_WORKERS', 0),
    )
    write_patch_manifest(output, manifest)
    return output


def train(cfg: dict, run_id: int, device: torch.device) -> None:
    names = checked_semantic_names(cfg)
    weights = cfgget(cfg, 'TASK.CHANNEL_WEIGHTS', [1.] * len(names))
    if len(weights) != len(names) or any(float(v) <= 0 for v in weights):
        raise ValueError('TASK.CHANNEL_WEIGHTS must contain one positive weight per semantic channel')
    train_path = prepare_once(prepare_patch_data, cfg, 'TRAIN', names)
    val_path = prepare_once(prepare_patch_data, cfg, 'VAL', names)
    train_ds = ZarrPatchLoader(cfg, train_path, if_val=False)
    val_ds = ZarrPatchLoader(cfg, val_path, if_val=True)
    if cfgget(cfg, 'TRAIN.AUTO_BATCH_SIZE', False):
        if cfgget(cfg, 'TRAIN.RESUME', False):
            input_latest, _ = training_checkpoint_paths(checkpoint_read_path(cfg, run_id))
            saved_batch = read_checkpoint(input_latest).get('batch_size')
            if saved_batch is None:
                raise ValueError('Checkpoint has no saved batch size. Disable TRAIN.AUTO_BATCH_SIZE '
                                 'and set TRAIN.BATCH_SIZE to the original batch size to resume.')
            cfg['TRAIN']['BATCH_SIZE'] = int(saved_batch)
        else:
            from sknext.utils.auto_batch import determine_batch_size
            if str(cfgget(cfg, 'TRAIN.OPTIMIZER', 'ADAMW')).upper() != 'ADAMW':
                raise ValueError('Semantic-only runner currently supports TRAIN.OPTIMIZER: ADAMW')
            probe_loss = instance_segmentation_loss(
                channel_weights=weights, channel_names=names,
                bce_weight=float(cfgget(cfg, 'TRAIN.BCE_WEIGHT', 1.0)),
                dice_weight=float(cfgget(cfg, 'TRAIN.DICE_WEIGHT', 1.0)),
                auto_balance=bool(cfgget(cfg, 'TRAIN.AUTO_BALANCE', True)))
            log_message('Probing GPU memory for automatic training batch size...', flush=True)
            cfg['TRAIN']['BATCH_SIZE'] = determine_batch_size(
                lambda: make_model(cfg, device, parallel=False), probe_loss, train_ds, device,
                amp=bool(cfgget(cfg, 'TRAIN.AMP', True)),
                optimizer_options=dict(lr=float(cfgget(cfg, 'TRAIN.LR', 1e-4)),
                    weight_decay=float(cfgget(cfg, 'TRAIN.W_DECAY', 0.01)),
                    betas=tuple(cfgget(cfg, 'TRAIN.OPT_BETAS', [0.9, 0.999]))),
                maximum=int(cfgget(cfg, 'TRAIN.AUTO_BATCH_MAX_PER_GPU', 64)),
                memory_fraction=float(cfgget(cfg, 'TRAIN.AUTO_BATCH_MEMORY_FRACTION', 0.85)))
        log_message(f"Automatic batch size: global={cfg['TRAIN']['BATCH_SIZE']}, "
                    f"per GPU={cfg['TRAIN']['BATCH_SIZE']//world_size()}", flush=True)
    loader = make_loader(train_ds, cfg, device)
    val_loader = make_loader(val_ds, cfg, device, training=False)
    model = make_model(cfg, device)
    log_message(model)
    print_model_parameters(model)
    print_cuda_memory(device, prefix="[SEMANTIC TRAIN] model loaded")
    resume = bool(cfgget(cfg, 'TRAIN.RESUME', False))
    if resume and cfgget(cfg, 'MODEL.LOAD_CHECKPOINT', False):
        raise ValueError("TRAIN.RESUME and MODEL.LOAD_CHECKPOINT are mutually exclusive")
    if not resume and cfgget(cfg, 'MODEL.LOAD_CHECKPOINT', False):
        load_model_checkpoint(model, cfg, run_id, device)
    loss_fn = instance_segmentation_loss(channel_weights=weights, channel_names=names,
                                         bce_weight=float(cfgget(cfg, 'TRAIN.BCE_WEIGHT', 1.0)),
                                         dice_weight=float(cfgget(cfg, 'TRAIN.DICE_WEIGHT', 1.0)),
                                         auto_balance=bool(cfgget(cfg, 'TRAIN.AUTO_BALANCE', True)))
    lr = float(cfgget(cfg, 'TRAIN.LR', 1e-4))
    if str(cfgget(cfg, 'TRAIN.OPTIMIZER', 'ADAMW')).upper() != 'ADAMW':
        raise ValueError('Semantic-only runner currently supports TRAIN.OPTIMIZER: ADAMW')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=float(cfgget(cfg, 'TRAIN.W_DECAY', 0.01)),
                                  betas=tuple(cfgget(cfg, 'TRAIN.OPT_BETAS', [0.9,0.999])))
    epochs = int(cfgget(cfg, 'TRAIN.EPOCHS', 100))
    steps = len(loader)
    report_steps = loss_log_steps(steps)
    sch_name = str(cfgget(cfg, 'TRAIN.LR_SCHEDULER.NAME', 'warmupcosine')).lower()
    if sch_name in {'warmupcosine', 'warmup_cosine'}:
        scheduler = build_warmup_cosine_scheduler(
            optimizer, total_steps=epochs*steps, steps_per_epoch=steps,
            warmup_epochs=int(cfgget(cfg, 'TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS', 5)),
            min_lr=float(cfgget(cfg, 'TRAIN.LR_SCHEDULER.MIN_LR', 1e-6)),
        )
    elif sch_name in {'one_cycle', 'onecycle'}:
        scheduler = build_onecycle_scheduler(optimizer, max_lr=lr, total_steps=epochs*steps)
    else:
        raise ValueError(f'Unsupported LR scheduler: {sch_name}')
    amp = device.type == 'cuda' and bool(cfgget(cfg, 'TRAIN.AMP', True))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    ckpt = checkpoint_path(cfg, run_id)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, stagnant = float('inf'), 0
    patience = int(cfgget(cfg, 'TRAIN.PATIENCE', 20))
    latest = ckpt.with_name(ckpt.stem + '_latest.pth')
    model_identity_cfg = dict(cfgget(cfg, 'MODEL', {}))
    model_identity_cfg.pop('CHECKPOINT_ALLOW_PARTIAL', None)
    model_identity_cfg.pop('CHECKPOINT_INPUT_PATH', None)
    identity = hashlib.sha256(json.dumps({
        'model': model_identity_cfg, 'channels': names, 'weights': list(weights),
        'normalization': normalize_options(cfg), 'augmentation': cfgget(cfg, 'AUGMENTOR', {}),
        'patch': list(cfgget(cfg, 'DATA.PATCH_SIZE', [])),
        'training': {key: cfgget(cfg, 'TRAIN.'+key) for key in
                     ['BATCH_SIZE','EPOCHS','LR','W_DECAY','OPT_BETAS','OPTIMIZER','LR_SCHEDULER',
                      'BCE_WEIGHT','DICE_WEIGHT','AUTO_BALANCE']},
        'train_path': str(train_path.resolve()), 'val_path': str(val_path.resolve()),
        'train_samples': len(train_ds), 'val_samples':len(val_ds),
        'input_files': [
            (str(file.resolve()),file.stat().st_size,file.stat().st_mtime_ns)
            for location in (cfgget(cfg,'DATA.TRAIN.PATH'), cfgget(cfg,'DATA.TRAIN.GT_PATH'),
                             cfgget(cfg,'DATA.VAL.PATH'), cfgget(cfg,'DATA.VAL.GT_PATH'))
            for file in sorted(Path(location).iterdir())
            if file.is_file() and file.suffix.lower() in {'.tif', '.tiff'}
        ],
        'steps':steps}, sort_keys=True, default=str).encode()).hexdigest()
    start_epoch = 0
    if resume:
        input_latest, input_best = training_checkpoint_paths(checkpoint_read_path(cfg, run_id))
        restoration = restore_training_checkpoint(
            model, optimizer, scheduler,
            latest_path=input_latest,
            best_path=input_best,
            identity=identity, epochs=epochs,
            expected_architecture='U_NeXt_V2',
            expected_channels=names,
            allow_partial=bool(cfgget(cfg, 'MODEL.CHECKPOINT_ALLOW_PARTIAL', False)),
            scaler=scaler)
        start_epoch = restoration['epoch']
        best = restoration['best_val_loss']
        stagnant = restoration['epochs_without_improvement']
        log_message(f"Semantic training {restoration['mode']} from "
              f"{restoration['source']}, next epoch {start_epoch + 1}", flush=True)
    workdir = Path(cfgget(cfg, 'PATHS.RESULT_DIR.PATH_',
                          str(Path(cfgget(cfg, 'PATHS.RESULT_DIR.PATH', './result')) / 'results' / str(run_id))))
    chart_dir = Path(cfgget(cfg, 'PATHS.RESULT_DIR.OUTPUT_CHART', str(workdir / 'chart')))
    loss_chart = TrainingLossChart(workdir / 'semantic_history.jsonl',
                                   chart_dir / 'Loss.png', start_epoch) if primary() else NullWriter()
    for epoch in range(start_epoch, epochs):
        set_epoch(loader, epoch)
        model.train()
        train_sum = 0.
        for step, (inputs, targets) in enumerate(loader, start=1):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            context = f'[SEMANTIC] [TRAIN] [epoch={epoch+1}] [batch={step}]'
            check_finite([('inputs', inputs), ('targets', targets)],
                         context=context, device=device, synchronize=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(inputs)
                if isinstance(logits, dict):
                    logits = logits['pred']
                check_finite([('logits', logits)], context=context,
                             device=device, synchronize=True)
                loss = loss_fn(logits.float(), targets)
            check_finite([('loss', loss)], context=context, device=device, synchronize=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            check_finite(((f'gradient:{name}', p.grad) for name, p in model.named_parameters()),
                         context=context, device=device, synchronize=True)
            scaler.step(optimizer)
            scaler.update()
            check_finite(model.named_parameters(), context=context + ' [after optimizer]',
                         device=device, synchronize=True)
            scheduler.step()
            step_loss = float(loss.detach())
            train_sum += step_loss
            if step in report_steps:
                log_message(f"[SEMANTIC] [EPOCH{epoch+1:04d}/{epochs:04d}] [TRAIN] "
                      f"[BATCH{step:06d}/{steps:06d}] loss: {step_loss:.6f}, "
                      f"mean_loss: {train_sum/step:.6f}, "
                      f"lr: {optimizer.param_groups[0]['lr']:.6g}", flush=True)
        model.eval()
        valid_sum, count = 0., 0
        intersections = np.zeros(len(names), dtype=np.float64)
        unions = np.zeros(len(names), dtype=np.float64)
        with torch.inference_mode():
            for step, (inputs, targets) in enumerate(val_loader, start=1):
                inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                context = f'[SEMANTIC] [VAL] [epoch={epoch+1}] [batch={step}]'
                check_finite([('inputs', inputs), ('targets', targets)],
                             context=context, device=device)
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    logits = validation_model(model)(inputs)
                    if isinstance(logits, dict): logits = logits['pred']
                    check_finite([('logits', logits)], context=context, device=device)
                    loss = loss_fn(logits.float(), targets)
                check_finite([('loss', loss)], context=context, device=device)
                valid_sum += float(loss) * len(inputs)
                count += len(inputs)
                binary = torch.sigmoid(logits.float()) >= 0.5
                truth = targets >= 0.5
                dims = (0, 2, 3, 4)
                intersections += (binary & truth).sum(dim=dims).cpu().numpy()
                unions += (binary | truth).sum(dim=dims).cpu().numpy()
        totals = reduce_sums([train_sum, valid_sum, count, *intersections, *unions], device)
        train_sum = totals[0] / world_size()
        valid_sum, count = totals[1:3]
        intersections = np.asarray(totals[3:3+len(names)])
        unions = np.asarray(totals[3+len(names):])
        mean_val = valid_sum / max(1, count)
        loss_chart.log(epoch + 1, {'train_loss': train_sum / max(1, steps),
                                   'val_loss': mean_val})
        ious = np.divide(intersections, unions, out=np.ones_like(intersections), where=unions>0)
        log_message(f'Epoch {epoch+1:4d}/{epochs}: train={train_sum/max(1, steps):.5f}, '
              f'val={mean_val:.5f}, IoU={dict(zip(names, np.round(ious, 4)))}', flush=True)
        if (epoch+1) % 5 == 0:
            print_cuda_memory(device, prefix=f"[SEMANTIC TRAIN] epoch {epoch+1}, after validation",
                              all_devices=True)
        if mean_val < best:
            best, stagnant = mean_val, 0
            if primary():
                torch.save({'model_state_dict': model_state_dict(model), 'semantic_channels': names,
                            'epoch': epoch+1, 'val_loss': best, 'input_channels': int(cfgget(cfg, 'DATA.PATCH_SIZE')[-1]),
                            'architecture': 'U_NeXt_V2_semantic_only'}, ckpt)
            log_message(f'Checkpoint saved: {ckpt}', flush=True)
        else:
            stagnant += 1
            log_message(f'no improvement, Patience: {stagnant:04d}/{patience:04d}', flush=True)
        rng_states = training_rng_states()
        if primary():
            np_rng = np.random.get_state()
            state = {'format_version':2, 'epoch':epoch+1, 'identity':identity,
                     'batch_size':int(cfgget(cfg, 'TRAIN.BATCH_SIZE', 1)),
                     'model_state_dict':model_state_dict(model),
                     'optimizer_state_dict':optimizer.state_dict(),
                     'scheduler_state_dict':scheduler.state_dict(),
                     'scaler_state_dict':scaler.state_dict(),
                     'best':best, 'stagnant':stagnant,
                     'rng_python':random.getstate(),
                     'rng_numpy':(np_rng[0], np_rng[1].tolist(), np_rng[2], np_rng[3], np_rng[4]),
                     'rng_torch':torch.get_rng_state(),
                     'rng_cuda':rng_states[0]['rng_cuda'], 'rng_by_rank':rng_states}
            tmp = latest.with_name('.' + latest.name + '.tmp')
            try:
                torch.save(state, tmp)
                os.replace(tmp, latest)
            finally:
                if tmp.exists(): tmp.unlink()
        if patience > 0 and stagnant >= patience:
            log_message('Early stopping', flush=True)
            break


class _TiffReader:
    """Expose a ZYX or CZYX TIFF through the block reader interface."""

    def __init__(self, path: Path):
        try:
            data = tifffile.memmap(path)
        except (ValueError, TypeError, tifffile.TiffFileError):
            data = tifffile.imread(path)
        if data.ndim == 3:
            data = data[None, ...]
        if data.ndim != 4:
            raise ValueError(f'TIFF must be ZYX or CZYX: {path}')
        self.data = data
        self.shape = tuple(data.shape)

    def __getitem__(self, key):
        return self.data[key]

    def close(self):
        del self.data


def _input_reader(path: Path, channel_indices: list[int], region=()):
    if path.suffix.lower() in {'.tif', '.tiff'}:
        reader = _TiffReader(path)
    else:
        kind = detect_path_type(path)
        if kind == 'ims':
            reader = IMSReader(path, channel=channel_indices)
            channel_indices = list(range(len(channel_indices)))
        elif kind == 'zarr':
            reader = ZarrIOManager(path, mode='r')
        else:
            raise ValueError(f'Inference expects TIFF, .ims or CZYX OME-Zarr, got {path}')
    return select_inference_region(reader, region), channel_indices


def _window(patch: tuple[int, int, int]) -> np.ndarray:
    axes = [np.maximum(np.hanning(length).astype('float32'), 0.05) if length > 2
            else np.ones(length, dtype=np.float32) for length in patch]
    return axes[0][:,None,None] * axes[1][None,:,None] * axes[2][None,None,:]


def _prediction_model_result(model, tensor):
    out = model(tensor)
    if isinstance(out, dict):
        out = out['pred']
    return out


def _semantic_batch_probabilities(model, patches, device, amp):
    # Keep GPU tensors in a separate frame so OOM recovery can release them.
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        xx = torch.from_numpy(np.stack(patches)).to(device)
        return torch.sigmoid(_prediction_model_result(model, xx).float()).cpu().numpy()


def _predict_block(model, raw: np.ndarray, cfg: dict, device: torch.device,
                   names: list[str], amp: bool) -> np.ndarray:
    """Infer one bounded CZYX block and blend overlapping patch probabilities."""
    patch_size = spatial_patch(cfg)
    sz = raw.shape[1:]
    accum = np.zeros((len(names), *sz), dtype=np.float32)
    divisor = np.zeros(sz, dtype=np.float32)
    win = _window(patch_size)
    overlap = overlap_voxels(cfg, 'INFER')
    coords = list(patch_coordinates_iter(sz, patch_size, overlap, (0,0,0)))
    from sknext.utils.parallel import predict_inference_batches, resolve_inference_batch
    batch_size = resolve_inference_batch(model, cfg, device, 'semantic', amp=amp)
    from sknext.data.preprocessing import fill_inference_zeros, inference_zero_mask
    norm = normalize_options(cfg)
    zero_fill_mode = cfgget(cfg, 'INFER.ZERO_FILL_MODE', 'percentile')
    skip_empty = bool(cfgget(cfg, 'INFER.SKIP_ZERO_PATCHES', True))

    def predict(patches):
        return _semantic_batch_probabilities(model, patches, device, amp)

    batch_start = 0
    while batch_start < len(coords):
        coords_batch = coords[batch_start:batch_start+batch_size]
        tensor_patches = []
        nonempty_indices = []
        for i, coord in enumerate(coords_batch):
            z0,z1 = coord[0]; y0,y1=coord[1]; x0,x1=coord[2]
            raw_patch = raw[:,z0:z1,y0:y1,x0:x1]
            if skip_empty and not np.any(raw_patch):
                continue
            raw_patch = fill_inference_zeros(raw_patch, zero_fill_mode)
            raw_patch = reflect_padding_img(raw_patch, patch_size)
            raw_patch = preprocess_img(raw_patch, norm).astype(np.float32, copy=False)
            tensor_patches.append(raw_patch)
            nonempty_indices.append(i)
        if nonempty_indices:
            probabilities = predict_inference_batches(model, cfg, device, tensor_patches, predict)
            batch_size = resolve_inference_batch(model, cfg, device, 'semantic', amp=amp)
        else:
            probabilities = np.zeros((0,len(names),*patch_size),dtype=np.float32)
        results = {i: probabilities[j] for j,i in enumerate(nonempty_indices)}
        for i, coord in enumerate(coords_batch):
            z0,z1=coord[0]; y0,y1=coord[1]; x0,x1=coord[2]
            actual = (int(z1-z0), int(y1-y0), int(x1-x0))
            weight = win[:actual[0], :actual[1], :actual[2]]
            if i in results:
                prob = results[i][:,:actual[0],:actual[1],:actual[2]]
                accum[:, z0:z1,y0:y1,x0:x1] += prob * weight[None]
            divisor[z0:z1,y0:y1,x0:x1] += weight
        batch_start += len(coords_batch)
    accum /= np.maximum(divisor[None], 1e-8)
    missing = inference_zero_mask(raw, cfgget(cfg, 'INFER.MASK_ZERO_OUTPUT', True))
    if missing is not None:
        accum[:, missing] = 0
    return accum


def _resolved_output(cfg: dict, run_id: int) -> Path:
    value = cfgget(cfg, 'DATA.INFER.GT_PATH', '')
    if not value:
        raise ValueError('DATA.INFER.GT_PATH must specify the semantic segmentation output')
    path = Path(value)
    return path if path.name.endswith('.zarr') else path / f'semantic_{run_id}.ome.zarr'


def _inference_jobs(cfg: dict, run_id: int) -> list[tuple[Path, Path]]:
    """Resolve one output per TIFF, preserving existing IMS/Zarr output paths."""
    source = Path(cfgget(cfg, 'DATA.INFER.PATH', ''))
    kind = detect_path_type(source)
    if kind != 'dir':
        return [(source, _resolved_output(cfg, run_id))]
    sources = get_tif_path_in_folder(source)
    if not sources:
        raise ValueError(f'No TIFF files found in {source}')
    value = cfgget(cfg, 'DATA.INFER.GT_PATH', '')
    if not value:
        raise ValueError('DATA.INFER.GT_PATH must specify the semantic segmentation output')
    output_dir = Path(value)
    if output_dir.suffix.lower() == '.zarr' or (output_dir.exists() and not output_dir.is_dir()):
        raise ValueError('TIFF folder inference requires DATA.INFER.GT_PATH to be an output directory')
    jobs = [(path, output_dir / f'{path.stem}_semantic_{run_id}.ome.zarr') for path in sources]
    if len({str(output).casefold() for _, output in jobs}) != len(jobs):
        raise ValueError('TIFF filenames must have unique stems to avoid duplicate output paths')
    return jobs


def infer(cfg: dict, run_id: int, device: torch.device, overwrite: bool=False) -> None:
    jobs = _inference_jobs(cfg, run_id)
    names = checked_semantic_names(cfg)
    from sknext.utils.inference_workers import BlockPool, parallel_inference_enabled
    from contextlib import ExitStack
    use_pool = parallel_inference_enabled(cfg, device)
    model = None
    if not use_pool:
        model = make_model(cfg, device)
        load_model_checkpoint(model, cfg, run_id, device)
        model.eval()
        print_model_parameters(model)
    amp = device.type == 'cuda' and bool(cfgget(cfg, 'INFER.AMP', True))
    channels = list(map(int, cfgget(cfg, 'DATA.INFER.CHANNEL', [0])))
    if len(channels) != int(cfgget(cfg, 'DATA.PATCH_SIZE')[-1]):
        raise ValueError('DATA.INFER.CHANNEL length must equal DATA.PATCH_SIZE[-1]')
    with ExitStack() as stack:
        pool = stack.enter_context(BlockPool(cfg, run_id, 'semantic')) if use_pool else None
        for source, output in jobs:
            log_message(f'[SEMANTIC INFER] source: {source}', flush=True)
            _infer_source(model, cfg, run_id, device, names, channels, amp, source, output, overwrite, pool)


def _infer_source(model, cfg: dict, run_id: int, device: torch.device,
                  names: list[str], channels: list[int], amp: bool,
                  source: Path, output: Path, overwrite: bool, pool=None) -> None:
    """Segment one source with independent output stores and resume progress."""
    from sknext.data.preprocessing import zero_fill_policy
    if output.resolve() == source.resolve():
        raise ValueError('DATA.INFER.GT_PATH must not overwrite the input data store')
    output.parent.mkdir(parents=True, exist_ok=True)
    progress = output.parent / (output.name + '.progress.json')
    reader, logical_channels = _input_reader(source, channels, cfgget(cfg, 'DATA.INFER.REGION_ZYX', []))
    try:
        if not logical_channels or min(logical_channels) < 0 or max(logical_channels) >= reader.shape[0]:
            raise ValueError(f'DATA.INFER.CHANNEL index out of range for {source}')
        zyx = tuple(map(int, reader.shape[1:]))
        core_factor = np.asarray(cfgget(cfg, 'DATA.INFER.BLOCK_CENTRAL_FACTOR', [1,2,2]), dtype=int)
        if core_factor.shape != (3,) or np.any(core_factor < 1):
            raise ValueError('DATA.INFER.BLOCK_CENTRAL_FACTOR must have three positive integers')
        core_size = tuple((np.asarray(spatial_patch(cfg)) * core_factor).tolist())
        halo = tuple(map(int, cfgget(cfg, 'DATA.INFER.HALO', []) or
                                [max(1,x//2) for x in spatial_patch(cfg)]))
        if len(halo) != 3 or min(halo) < 0:
            raise ValueError('DATA.INFER.HALO must contain nonnegative ZYX widths')
        num_core = tuple(math.ceil(n / c) for n,c in zip(zyx, core_size))
        run_meta = {'source': str(source.resolve()), 'source_shape':list(zyx), 'channels':names,
                    'format_version': 2,
                    'patch_size':list(spatial_patch(cfg)), 'core_size':list(core_size),
                    'halo':list(halo), 'input_channels':channels,
                    'normalization': normalize_options(cfg),
                    'zero_fill_policy': zero_fill_policy(cfgget(cfg, 'INFER.ZERO_FILL_MODE', 'percentile')),
                    'overlap_voxels': list(overlap_voxels(cfg, 'INFER')),
                    'skip_zero_patches': bool(cfgget(cfg, 'INFER.SKIP_ZERO_PATCHES', True)),
                    'amp': amp,
                    'batch_size': (None if cfgget(cfg, 'INFER.AUTO_BATCH_SIZE', False) else
                                   int(cfgget(cfg, 'INFER.BATCH_SIZE', 0) or cfgget(cfg, 'TRAIN.BATCH_SIZE', 1))),
                    'checkpoint':str(checkpoint_read_path(cfg, run_id).resolve()),
                    'checkpoint_size':checkpoint_read_path(cfg, run_id).stat().st_size,
                    'checkpoint_mtime_ns':checkpoint_read_path(cfg, run_id).stat().st_mtime_ns,
                    'thresholds':get_thresholds(cfg,len(names)).tolist(),
                    'save_probabilities':bool(cfgget(cfg, 'INFER.SAVE_PROBABILITIES', False))}
        if cfgget(cfg, 'INFER.MASK_ZERO_OUTPUT', True):
            run_meta['mask_zero_output'] = True
        if cfgget(cfg, 'INFER.AUTO_BATCH_SIZE', False):
            run_meta['auto_batch_validation'] = 'single_patch_v1'
        if hasattr(reader, 'region_zyx'):
            run_meta['region_zyx'] = reader.region_zyx
        if run_meta['save_probabilities']:
            run_meta['probability_dtype'] = 'float32'
        if source.suffix.lower() in {'.tif', '.tiff'}:
            source_stat = source.stat()
            run_meta.update(source_size=source_stat.st_size, source_mtime_ns=source_stat.st_mtime_ns)
        if overwrite:
            if output.exists():
                from sknext.data.datasetIO import remove_zarr_if_exists
                remove_zarr_if_exists(output)
            if progress.exists(): progress.unlink()
        if progress.exists():
            saved = json.loads(progress.read_text())
            # Batch size only groups patches; completed progress tracks spatial blocks.
            # Keep it in metadata for reference, but allow it to change on resume.
            saved_meta = saved.get('meta') if isinstance(saved, dict) else None
            if not isinstance(saved_meta, dict):
                raise RuntimeError(f'Cannot resume from {progress}: missing or invalid run metadata. '
                                   'Choose a fresh DATA.INFER.GT_PATH to start a new prediction.')
            differences = []
            for field in sorted((saved_meta.keys() | run_meta.keys()) - {'batch_size'}):
                if field in saved_meta and field in run_meta and saved_meta[field] == run_meta[field]:
                    continue
                old = json.dumps(saved_meta[field]) if field in saved_meta else '<absent>'
                new = json.dumps(run_meta[field]) if field in run_meta else '<absent>'
                differences.append(f'  {field}: saved={old}, requested={new}')
            if differences:
                raise RuntimeError(
                    f'Cannot resume from {progress}. Settings differ:\n' + '\n'.join(differences) +
                    '\nRestore the saved settings to resume, or choose a fresh DATA.INFER.GT_PATH '
                    'to start a separate prediction.')
            if not output.exists():
                raise RuntimeError('Progress exists but output data is missing')
            completed = set(saved.get('completed', []))
        else:
            if output.exists():
                raise FileExistsError(f'Output already exists without progress metadata: {output}; use --overwrite')
            completed = set()
        thresholds = get_thresholds(cfg, len(names))
        # Keep probabilities in a *separate* OME-Zarr to avoid overloading labels.
        save_prob = bool(cfgget(cfg, 'INFER.SAVE_PROBABILITIES', False))
        prob_path = output.parent / (output.name[:-5] + '_prob.zarr')
        if save_prob and completed and not prob_path.exists():
            raise FileNotFoundError('Cannot resume probability output: probability store is missing')
        if save_prob and prob_path.exists() and not progress.exists() and not overwrite:
            raise FileExistsError(f'Probability store exists without progress: {prob_path}')
        if save_prob and overwrite and prob_path.exists():
            from sknext.data.datasetIO import remove_zarr_if_exists
            remove_zarr_if_exists(prob_path)
        # output store remains CZYX, but contains NO instance ID channel.
        patch = spatial_patch(cfg)
        chunks = (1, 2 * patch[0], 4 * patch[1], 4 * patch[2])
        with ZarrIOManager(output, shape=(len(names),*zyx), dtype='uint8', chunks=chunks,
                           mode='a', channel_names=[ch[2:] for ch in names]) as dst:
            dst.root.attrs['sknext_semantic_channels'] = names
            prob_writer = (ZarrIOManager(prob_path,shape=(len(names),*zyx),dtype='float32',
                                          mode='a',chunks=chunks,
                                          channel_names=[ch[2:] for ch in names],
                                          channel_windows=[(0.0, 1.0)] * len(names),
                                          image_name='SkNeXt sigmoid probability maps')
                           if save_prob else None)
            try:
                if hasattr(reader, 'region_zyx'):
                    dst.root.attrs['sknext_source_region_zyx'] = reader.region_zyx
                    if prob_writer is not None:
                        prob_writer.root.attrs['sknext_source_region_zyx'] = reader.region_zyx
                if prob_writer is not None:
                    prob_writer.root.attrs['sknext_prediction'] = {
                        'kind': 'sigmoid_probability', 'dtype': 'float32',
                        'channel_names': names, 'overlap_blending': 'weighted_mean',
                        'value_range': [0.0, 1.0],
                    }
                total = math.prod(num_core)
                def jobs():
                    block_id = 0
                    for zz in range(0, zyx[0], core_size[0]):
                        for yy in range(0, zyx[1], core_size[1]):
                            for xx in range(0, zyx[2], core_size[2]):
                                start = np.array([zz, yy, xx], dtype=int)
                                stop = np.minimum(start + core_size, zyx)
                                if block_id not in completed:
                                    yield dict(id=block_id, source=str(source), start=start, stop=stop,
                                               low=np.maximum(start-halo, 0), high=np.minimum(stop+halo, zyx))
                                block_id += 1

                def predict_local(job):
                    low, high = job['low'], job['high']
                    start, stop = job['start'], job['stop']
                    key = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
                    block = np.stack([reader[(ch, *key)] for ch in logical_channels], axis=0)
                    probs = _predict_block(model, block, cfg, device, names, amp)
                    local = tuple(slice(int(a-b), int(c-b)) for a, c, b in zip(start, stop, low))
                    return probs[(slice(None), *local)]

                results = pool.map(jobs()) if pool is not None else ((job, predict_local(job)) for job in jobs())
                for job, center_probs in results:
                    block_id, start, stop = job['id'], job['start'], job['stop']
                    write_key = (slice(None), *[slice(int(a), int(b)) for a, b in zip(start, stop)])
                    masks = (center_probs >= thresholds[:,None,None,None]).astype('uint8')
                    dst[write_key] = masks
                    if prob_writer is not None:
                        prob_writer[write_key] = np.clip(center_probs, 0., 1.).astype('float32', copy=False)
                    completed.add(block_id)
                    # Update progress atomically: a crash cannot truncate its JSON.
                    temporary = progress.with_name(progress.name + '.tmp')
                    temporary.write_text(json.dumps({'meta':run_meta, 'completed':sorted(completed)},indent=2))
                    os.replace(temporary, progress)
                    log_message(f'[BLOCK{block_id+1:07d}/{total:07d}] [INFER] results saved, '
                          f'core={start.tolist()}:{stop.tolist()}',flush=True)
                    if pool is None and (block_id+1) % 20 == 0:
                        print_cuda_memory(device, prefix=f"[SEMANTIC INFER] block {block_id+1}/{total}",
                                          all_devices=True)
                factors = [(1, 2, 2), (2, 4, 4), (4, 8, 8), (8, 16, 16), (16, 32, 32)]
                log_message('Building semantic label pyramid', flush=True)
                dst.build_pyramid(factors=factors, mode='nearest')
                if prob_writer is not None:
                    log_message('Building float32 probability pyramid', flush=True)
                    prob_writer.build_pyramid(factors=factors, mode='mean')
            finally:
                if prob_writer is not None: prob_writer.close()
        log_message(f'Semantic-only results saved to: {output}',flush=True)
    finally:
        reader.close()


def run(cfg: dict, run_id: int, device: torch.device, mode: str = 'auto',
        overwrite: bool = False):
    """Shared entry point for sknext and the standalone semantic CLI."""
    checked_semantic_names(cfg)
    if mode == 'auto':
        training_enabled = bool(cfgget(cfg, 'TRAIN.ENABLE', False))
        inference_enabled = bool(cfgget(cfg, 'INFER.ENABLE', False))
        if training_enabled == inference_enabled:
            raise ValueError('Choose exactly one: TRAIN.ENABLE=true or INFER.ENABLE=true, or pass --mode')
        mode = 'train' if training_enabled else 'infer'
    if mode not in {'train', 'infer'}:
        raise ValueError(f'Unknown semantic workflow mode: {mode}')
    log_message(f'Semantic-only workflow: {mode}, device={device}', flush=True)
    if mode == 'train':
        return train(cfg, run_id, device)
    return infer(cfg, run_id, device, overwrite=overwrite)


def main():
    parser = argparse.ArgumentParser(description='SkNeXt semantic-only training/inference (no SWC, no watershed)')
    parser.add_argument('--config',required=True)
    parser.add_argument('--mode',choices=['auto','train','infer'],default='auto',
                        help='auto reads TRAIN.ENABLE / INFER.ENABLE in the YAML')
    parser.add_argument('--run_id',type=int,default=0)
    parser.add_argument('--gpu',type=str,default='0',help="GPU indices/UUIDs or 'all'")
    parser.add_argument('--overwrite',action='store_true',help='Overwrite preexisting inference output')
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    if not isinstance(cfg,dict): raise ValueError('YAML must contain a mapping')
    from sknext.utils.parallel import configure_visible_devices
    configure_visible_devices(args.gpu)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    run(cfg, args.run_id, device, mode=args.mode, overwrite=args.overwrite)


if __name__=='__main__':
    main()
