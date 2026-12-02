"""DA3-derived point clouds with native DynSuperCLEVR mesh/pose supervision."""
import copy
import pickle
import numpy as np
from ..dataset import DatasetTemplate


def iou3d_cpu(a, b):
    from ...ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    bev_iou = boxes_bev_iou_cpu(np.ascontiguousarray(a, dtype=np.float32),
                                np.ascontiguousarray(b, dtype=np.float32))
    area_a, area_b = np.prod(a[:, 3:5], axis=1), np.prod(b[:, 3:5], axis=1)
    intersection_area = bev_iou * (area_a[:, None] + area_b[None, :]) / (1 + bev_iou)
    bottom = np.maximum((a[:, 2]-a[:, 5]/2)[:, None], (b[:, 2]-b[:, 5]/2)[None, :])
    top = np.minimum((a[:, 2]+a[:, 5]/2)[:, None], (b[:, 2]+b[:, 5]/2)[None, :])
    inter = intersection_area * np.maximum(top-bottom, 0)
    union = (area_a*a[:, 5])[:, None] + (area_b*b[:, 5])[None, :] - inter
    return inter / np.maximum(union, 1e-8)


def evaluate_detections(infos, detections, class_names, thresholds=(.25, .5)):
    """Class-wise score ranking, greedy one-to-one matching, 101 recall samples.

    This is a custom yaw-box 3D metric, not KITTI or an official DynSuperCLEVR metric.
    mAP excludes classes with no ground truth; their GT counts are still reported.
    """
    expected = [i['point_cloud']['lidar_idx'] for i in infos]
    by_id = {str(d['frame_id']): d for d in detections}
    if len(by_id) != len(detections) or set(by_id) != set(expected):
        raise ValueError('Evaluation requires exactly one prediction record per frame')
    metrics = {}; lines = ['DynSuperCLEVR custom 3D AP (101 recall samples; no difficulty levels)']
    for threshold in thresholds:
        aps = []
        for name in class_names:
            ground_truth = []; records = []; count = 0
            for fi, (sample, info) in enumerate(zip(expected, infos)):
                anno = info['annos']; det = by_id[sample]
                gt = anno['gt_boxes_lidar'][anno['name'] == name]
                chosen = np.asarray(det['name'], dtype=str) == name
                boxes = np.asarray(det['boxes_lidar'], dtype=np.float32).reshape(-1, 7)[chosen]
                scores = np.asarray(det['score'])[chosen]
                overlap = iou3d_cpu(boxes, gt)
                ground_truth.append(np.zeros(len(gt), dtype=bool)); count += len(gt)
                records.extend((float(score), fi, overlap[j]) for j, score in enumerate(scores))
            metrics['GT/'+name] = count
            if not count:
                continue
            records.sort(key=lambda r: -r[0])
            true_positive = np.zeros(len(records))
            for j, (_, fi, overlap) in enumerate(records):
                candidates = np.flatnonzero(~ground_truth[fi])
                if len(candidates):
                    best = candidates[np.argmax(overlap[candidates])]
                    if overlap[best] >= threshold:
                        true_positive[j] = 1; ground_truth[fi][best] = True
            tp = np.cumsum(true_positive); fp = np.cumsum(1-true_positive)
            recall = tp/count; precision = tp/np.maximum(tp+fp, 1)
            ap = 100 * np.mean([precision[recall >= r].max() if np.any(recall >= r) else 0
                                for r in np.linspace(0, 1, 101)])
            metrics['AP3D@%.2f/%s' % (threshold, name)] = float(ap); aps.append(ap)
            lines.append('%s AP3D@%.2f: %.4f (GT=%d)' % (name, threshold, ap, count))
        if aps:
            metrics['mAP3D@%.2f' % threshold] = float(np.mean(aps))
            lines.append('mAP3D@%.2f: %.4f' % (threshold, np.mean(aps)))
    return '\n'.join(lines), metrics


class DynSuperCLEVRDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training,
                         root_path=root_path, logger=logger)
        self.infos = []
        for path in dataset_cfg.INFO_PATH[self.mode]:
            with (self.root_path/path).open('rb') as f:
                self.infos.extend(pickle.load(f))
        if not self.infos:
            raise ValueError('No completed frames in split %s; check conversion STATUS.json' % self.mode)
        self.points_dir = self.root_path / dataset_cfg.get('POINTS_DIR', 'points')
        self.points_format = dataset_cfg.get('POINTS_FORMAT', 'npy')
        if self.points_format not in ('npy', 'npz_rgb'):
            raise ValueError('Unsupported point format: ' + self.points_format)
        if self.points_format == 'npz_rgb':
            expected = ['x', 'y', 'z', 'r', 'g', 'b']
            if list(dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list) != expected:
                raise ValueError('Dense RGB clouds require source features ' + str(expected))
        if logger:
            logger.info('DynSuperCLEVR: %d frames (%s), points=%s, format=%s',
                        len(self.infos), self.mode, self.points_dir, self.points_format)

    def __len__(self):
        return len(self.infos) * (self.total_epochs if self._merge_all_iters_to_one_epoch else 1)

    def get_points(self, sample):
        if self.points_format == 'npy':
            return np.load(self.points_dir / (sample + '.npy'))
        with np.load(self.points_dir / (sample + '.npz')) as cloud:
            xyz, rgb = cloud['xyz'], cloud['rgb']
        if (xyz.dtype != np.float32 or rgb.dtype != np.uint8
                or xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape):
            raise ValueError('Invalid dense XYZ/RGB arrays: ' + sample)
        # Keep all exported points and expose appearance as normalized RGB.
        return np.concatenate((xyz, rgb.astype(np.float32) / 255.0), axis=1)

    def __getitem__(self, index):
        info = self.infos[index % len(self.infos)]
        sample = info['point_cloud']['lidar_idx']
        points = self.get_points(sample)
        annos = copy.deepcopy(info['annos'])
        return self.prepare_data({'frame_id': sample, 'points': points,
                                  'gt_names': annos['name'], 'gt_boxes': annos['gt_boxes_lidar']})

    def evaluation(self, det_annos, class_names, **kwargs):
        if kwargs.get('eval_metric', 'dynsuperclevr') != 'dynsuperclevr':
            raise ValueError('Use EVAL_METRIC: dynsuperclevr for these five classes')
        return evaluate_detections(self.infos, det_annos, class_names,
                                   self.dataset_cfg.get('EVAL_IOU_THRESHOLDS', [.25, .5]))
