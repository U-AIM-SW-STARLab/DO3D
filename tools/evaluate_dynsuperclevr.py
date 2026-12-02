#!/usr/bin/env python3
"""Evaluate DO3D (LION-Mamba) on DynSuperCLEVR and save AP JSON plus RGB prediction images.

Reuses eval_utils.eval_one_epoch and the existing dataset AP implementation.
--predictions re-scores an existing full prediction file on CPU without inference.
"""
import _init_path
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch
import yaml
from dynsuperclevr_eval_outputs import (filter_predictions, format_ap_table, metric_rows,
                                       render_predictions, select_visual_frames, verify_predictions)

TOOLS = Path(__file__).resolve().parent
DATA_ROOT = TOOLS.parent / 'data'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', type=Path, default=TOOLS / 'cfgs/do3d_models/do3d_v1.0.yaml')
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--data_path', type=Path, help='Dataset root containing points/ and dyn_infos_val.pkl')
    parser.add_argument('--source_path', type=Path, default=DATA_ROOT / 'DynSuperCLEVR', help='Native dataset root containing videos/frames/')
    parser.add_argument('--calibration_path', type=Path, help='Depth NPZ directory; defaults to <data_path>/depth')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--batch_size', type=int, default=8, help='Total evaluation batch across GPUs')
    parser.add_argument('--workers', type=int, default=2, help='Loader workers per GPU')
    parser.add_argument('--visual_num', type=int, default=10, help='Number of RGB prediction PNGs; 0 disables rendering')
    parser.add_argument('--visual_frames', nargs='+', help='Explicit frame IDs instead of seeded selection; count must equal visual_num')
    parser.add_argument('--visual_score_thresh', type=float, help='Display cutoff; defaults to score_thresh')
    parser.add_argument('--score_thresh', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--memory_fraction', type=float, default=.25, help='CUDA allocator fraction per evaluation process')
    parser.add_argument('--predictions', type=Path, help='Reuse saved result.pkl and run scoring/rendering on CPU')
    parser.add_argument('--prediction_metadata', type=Path, help='Provenance JSON for --predictions; defaults to metrics.json beside it')
    parser.add_argument('--launcher', choices=['none', 'pytorch'], default='none')
    parser.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int, default=0)
    args = parser.parse_args()
    for key in ['cfg_file', 'ckpt', 'data_path', 'source_path', 'calibration_path', 'output_dir', 'predictions', 'prediction_metadata']:
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    if args.batch_size < 1 or args.workers < 0 or args.visual_num < 0:
        parser.error('batch_size must be positive; workers and visual_num must be nonnegative')
    if not 0 <= args.score_thresh <= 1 or not 0 < args.memory_fraction <= 1:
        parser.error('Invalid score_thresh or memory_fraction')
    args.visual_score_thresh = args.score_thresh if args.visual_score_thresh is None else args.visual_score_thresh
    if not args.score_thresh <= args.visual_score_thresh <= 1:
        parser.error('visual_score_thresh must be between score_thresh and 1')
    if args.predictions and args.launcher != 'none':
        parser.error('--predictions is a single-process CPU operation')
    return args


def freeze_checkpoint(source, destination):
    for _ in range(3):
        before = source.stat()
        raw = source.read_bytes()
        after = source.stat()
        if (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size):
            break
    else:
        raise RuntimeError('Checkpoint changed while being copied; retry with a completed checkpoint')
    saved = torch.load(io.BytesIO(raw), map_location='cpu')
    temp = destination.with_suffix('.tmp')
    temp.write_bytes(raw)
    temp.replace(destination)
    return {'source': str(source), 'snapshot': str(destination), 'sha256': hashlib.sha256(raw).hexdigest(),
            'epoch_field': saved.get('epoch'), 'optimizer_steps': saved.get('it'),
            'saved_utc': datetime.fromtimestamp(after.st_mtime, timezone.utc).isoformat()}


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    args = parse_args()
    # Base YAML paths in this repository are relative to tools/, while CLI paths
    # above are resolved relative to the user's calling directory.
    os.chdir(TOOLS)
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils
    from eval_utils.eval_utils import eval_one_epoch
    cfg_from_yaml_file(str(args.cfg_file), cfg)
    if cfg.DATA_CONFIG.DATASET != 'DynSuperCLEVRDataset':
        raise ValueError('This runner expects a DynSuperCLEVR dataset configuration')
    if args.data_path is not None:
        cfg.DATA_CONFIG.DATA_PATH = str(args.data_path)
    data_path = Path(cfg.DATA_CONFIG.DATA_PATH).resolve()
    calibration_path = args.calibration_path or data_path / 'depth'
    cfg.MODEL.POST_PROCESSING.SCORE_THRESH = args.score_thresh
    cfg.MODEL.POST_PROCESSING.EVAL_METRIC = 'dynsuperclevr'
    torch.set_num_threads(2)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    distributed = args.launcher == 'pytorch'
    rank, world_size = 0, 1
    if not args.predictions:
        if not torch.cuda.is_available():
            raise RuntimeError('Inference requires CUDA; --predictions supports CPU-only re-scoring')
        local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
        torch.cuda.set_device(local_rank)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, local_rank)
        if distributed:
            torch.distributed.init_process_group(backend='nccl')
            rank, world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
    cfg.LOCAL_RANK = rank
    if args.batch_size % world_size:
        raise ValueError('batch_size must be divisible by the number of GPU workers')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'metrics.json').exists() or (output / 'run.json').exists():
        raise FileExistsError('Use a new output directory to preserve earlier results: ' + str(output))
    if distributed:
        torch.distributed.barrier()
    logger = common_utils.create_logger(output / ('evaluation.log' if rank == 0 else 'worker_%d.log' % rank), rank=rank)
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, args.batch_size // world_size,
                                        distributed, root_path=data_path, workers=args.workers,
                                        logger=logger, training=False, seed=args.seed)
    classes = list(cfg.CLASS_NAMES)
    thresholds = list(cfg.DATA_CONFIG.get('EVAL_IOU_THRESHOLDS', [.25, .5]))
    frames = args.visual_frames if args.visual_frames is not None else select_visual_frames(dataset.infos, args.visual_num, args.seed)
    if args.visual_frames is not None and (len(frames) != args.visual_num or len(set(frames)) != len(frames)):
        raise ValueError('visual_frames must contain visual_num unique IDs')
    if not set(frames).issubset({str(i['frame_id']) for i in dataset.infos}):
        raise ValueError('A requested visualization frame is outside this evaluation split')
    for frame in frames:
        sid, fi = map(int, frame.split('_'))
        for file in [calibration_path / (frame + '.npz'), args.source_path / 'videos/frames' / ('super_clevr_%d' % sid) / ('rgba_%05d.png' % fi)]:
            if not file.is_file():
                raise FileNotFoundError(file)
    started = time.monotonic()
    if rank == 0:
        checkpoint = freeze_checkpoint(args.ckpt, output / 'checkpoint_snapshot.pth')
        run = {'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
               'checkpoint': checkpoint, 'data_path': str(data_path), 'source_path': str(args.source_path),
               'calibration_path': str(calibration_path), 'model_config': str(args.cfg_file),
               'mode': 'saved_predictions' if args.predictions else 'checkpoint_inference',
               'source_predictions': str(args.predictions) if args.predictions else None,
               'score_threshold': args.score_thresh, 'visual_score_threshold': args.visual_score_thresh,
               'visual_frame_ids': frames, 'visual_num_requested': args.visual_num,
               'batch_size': args.batch_size, 'workers_per_gpu': args.workers,
               'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
               'dataset_info_sha256': {str(f): sha256(data_path / f) for f in cfg.DATA_CONFIG.INFO_PATH['test']}}
        (output / 'run.json').write_text(json.dumps(plain(run), indent=2) + '\n')
        (output / 'config.yaml').write_text(yaml.safe_dump(plain(cfg), sort_keys=False))
    if distributed:
        torch.distributed.barrier()
    if args.predictions:
        provenance = args.prediction_metadata or args.predictions.parent / 'metrics.json'
        saved_report = json.loads(provenance.read_text())
        saved_sha = saved_report.get('checkpoint_snapshot_sha256', saved_report.get('checkpoint', {}).get('sha256'))
        if saved_sha != checkpoint['sha256']:
            raise ValueError('Saved predictions do not match the requested checkpoint SHA-256')
        saved_pred_sha = saved_report.get('prediction_file_sha256', saved_report.get('result_sha256'))
        if saved_pred_sha != sha256(args.predictions):
            raise ValueError('Saved prediction file does not match its provenance hash')
        saved_infos = saved_report.get('dataset_info_sha256', {})
        saved_info_sha = saved_report.get('source_infos_sha256')
        expected_hashes = set(saved_infos.values()) or {saved_info_sha}
        if expected_hashes != set(run['dataset_info_sha256'].values()):
            raise ValueError('Saved predictions were evaluated with different dataset info files')
        if args.score_thresh < saved_report['score_threshold']:
            raise ValueError('Cannot lower the cutoff below that used to generate saved predictions')
        run['prediction_provenance'] = str(provenance)
        with args.predictions.open('rb') as handle:
            predictions = pickle.load(handle)
        verify_predictions(dataset.infos, predictions, classes)
        predictions = filter_predictions(predictions, args.score_thresh)
        with (output / 'result.pkl').open('wb') as handle:
            pickle.dump(predictions, handle, protocol=4)
        _, metrics = dataset.evaluation(predictions, classes, eval_metric='dynsuperclevr')
    else:
        model = build_network(cfg.MODEL, len(classes), dataset)
        model.load_params_from_file(str(output / 'checkpoint_snapshot.pth'), logger, to_cpu=True)
        model.cuda()
        args.save_to_file = False
        args.infer_time = False
        with torch.no_grad():
            metrics = eval_one_epoch(cfg, args, model, loader, 'checkpoint', logger,
                                     dist_test=distributed, result_dir=output)
        del model
        torch.cuda.empty_cache()
        # Release the process group before rank 0 starts CPU-only rendering.
        if distributed:
            torch.distributed.destroy_process_group()
        if rank != 0:
            return
        with (output / 'result.pkl').open('rb') as handle:
            predictions = pickle.load(handle)
        verify_predictions(dataset.infos, predictions, classes)
    table = format_ap_table(metrics, classes, thresholds)
    logger.info('\n%s', table)
    (output / 'metrics.txt').write_text(table + '\n')
    visualizations = render_predictions(predictions, frames, args.source_path, calibration_path,
                                        output / 'visualizations', args.visual_score_thresh) if frames else []
    report = dict(run, completed_utc=datetime.now(timezone.utc).isoformat(), state='complete',
                  elapsed_seconds=time.monotonic() - started, frames=len(dataset.infos),
                  scenes=len({i['scene_id'] for i in dataset.infos}), coverage_verified=True,
                  metric='Custom upright-box 3D AP, 101 recall samples, percent; no difficulty levels',
                  iou_thresholds=thresholds, classes=classes, per_class=metric_rows(metrics, classes, thresholds),
                  mAP={'%.2f' % t: metrics['mAP3D@%.2f' % t] for t in thresholds}, metrics=metrics,
                  result_file=str(output / 'result.pkl'), result_sha256=sha256(output / 'result.pkl'),
                  visualizations=visualizations)
    (output / 'metrics.json').write_text(json.dumps(plain(report), indent=2, allow_nan=False) + '\n')
    (output / 'run.json').write_text(json.dumps(plain(report), indent=2, allow_nan=False) + '\n')
    print('JSON: %s\nRGB prediction images: %s (%d files)' %
          (output / 'metrics.json', output / 'visualizations', len(visualizations)), flush=True)


if __name__ == '__main__':
    main()
