"""Tables, prediction checks and calibrated RGB overlays for DynSuperCLEVR."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from render_dynsuperclevr_predictions import COLORS, box_corners, project_box, overlay


def select_visual_frames(infos, count, seed=1024):
    """Select across scenes without consulting predictions, classes or AP."""
    if count < 0:
        raise ValueError('visual_num must be nonnegative')
    count = min(count, len(infos))
    groups = {}
    for info in infos:
        groups.setdefault(int(info['scene_id']), []).append(str(info['frame_id']))
    rng = np.random.default_rng(seed)
    selected = []
    for scene in rng.permutation(sorted(groups))[:count]:
        selected.append(str(rng.choice(sorted(groups[scene]))))
    if len(selected) < count:
        remaining = sorted({str(i['frame_id']) for i in infos} - set(selected))
        selected.extend(rng.choice(remaining, count - len(selected), replace=False).tolist())
    return selected


def verify_predictions(infos, predictions, class_names):
    expected = [str(i['point_cloud']['lidar_idx']) for i in infos]
    ids = [str(p['frame_id']) for p in predictions]
    if len(expected) != len(set(expected)) or len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError('Expected exactly one prediction record for every dataset frame')
    for pred in predictions:
        boxes = np.asarray(pred['boxes_lidar'])
        scores = np.asarray(pred['score'])
        if boxes.shape != (len(scores), 7) or len(pred['name']) != len(scores):
            raise ValueError('Invalid prediction shapes: ' + str(pred['frame_id']))
        if not (np.isfinite(boxes).all() and np.isfinite(scores).all()
                and (boxes[:, 3:6] > 0).all() and (scores >= 0).all() and (scores <= 1).all()):
            raise ValueError('Invalid prediction values: ' + str(pred['frame_id']))
        if not set(pred['name']).issubset(class_names):
            raise ValueError('Unknown predicted class')


def filter_predictions(predictions, threshold):
    result = []
    for pred in predictions:
        keep = np.asarray(pred['score']) >= threshold
        result.append({'frame_id': str(pred['frame_id']),
                       'name': np.asarray(pred['name'])[keep],
                       'score': np.asarray(pred['score'])[keep],
                       'boxes_lidar': np.asarray(pred['boxes_lidar'])[keep]})
    return result


def metric_rows(metrics, classes, thresholds):
    rows = []
    for name in classes:
        rows.append({'class': name, 'gt_boxes': int(metrics['GT/' + name]),
                     **{'AP3D@%.2f' % t: metrics.get('AP3D@%.2f/%s' % (t, name))
                        for t in thresholds}})
    return rows


def format_ap_table(metrics, classes, thresholds):
    headers = ['Class'] + ['3D AP@%.2f (%%)' % t for t in thresholds] + ['GT boxes']
    rows = []
    for row in metric_rows(metrics, classes, thresholds):
        rows.append([row['class']] + [('%0.4f' % row['AP3D@%.2f' % t])
                     if row['AP3D@%.2f' % t] is not None else 'N/A' for t in thresholds]
                    + [format(row['gt_boxes'], ',')])
    mean_label = 'mAP (all classes)' if all(metrics['GT/' + c] for c in classes) else 'mAP (present classes)'
    rows.append([mean_label] + ['%.4f' % metrics['mAP3D@%.2f' % t]
                 for t in thresholds] + [format(sum(r['gt_boxes'] for r in metric_rows(metrics, classes, thresholds)), ',')])
    widths = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]
    line = '+' + '+'.join('-' * (w + 2) for w in widths) + '+'
    def fmt(row):
        return '| ' + ' | '.join(v.ljust(widths[i]) for i, v in enumerate(row)) + ' |'
    return '\n'.join([line, fmt(headers), line] + [fmt(row) for row in rows[:-1]]
                     + [line, fmt(rows[-1]), line])


def render_predictions(predictions, frame_ids, source_path, calibration_path,
                       output_dir, score_threshold):
    by_id = {str(p['frame_id']): p for p in predictions}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for frame in frame_ids:
        sid, fi = map(int, frame.split('_'))
        rgb_path = Path(source_path) / 'videos/frames' / ('super_clevr_%d' % sid) / ('rgba_%05d.png' % fi)
        depth_path = Path(calibration_path) / (frame + '.npz')
        with Image.open(rgb_path) as im:
            rgb = im.convert('RGB')
        with np.load(depth_path) as z:
            h, w = z['depth_z_m'].shape
            intrinsic = np.diag([rgb.width / w, rgb.height / h, 1.]) @ z['intrinsic']
            c2w = z['camera_to_world']
        det = by_id[frame]
        records = []
        for index in np.argsort(-np.asarray(det['score']), kind='stable'):
            if det['score'][index] < score_threshold:
                continue
            name = str(det['name'][index])
            records.append({'id': 'P%d' % (len(records) + 1), 'name': name,
                            'score': float(det['score'][index]), 'color': COLORS[name],
                            'segments': project_box(box_corners(det['boxes_lidar'][index]), intrinsic, c2w)})
        target = output_dir / (frame + '_rgb_predictions.png')
        overlay(rgb, records).save(target)
        results.append({'frame_id': frame, 'file': str(target), 'boxes_drawn': len(records),
                        'rgb_source': str(rgb_path), 'calibration_source': str(depth_path)})
    return results
