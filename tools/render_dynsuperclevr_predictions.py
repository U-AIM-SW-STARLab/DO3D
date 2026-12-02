#!/usr/bin/env python3
"""Render real DynSuperCLEVR predictions on RGB and the exact stored input cloud.

Creates paired PNGs and an offline HTML viewer with linked confidence filtering,
rotatable 3D, and optional ground truth. No detector inference is performed here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {'Car': '#36b879', 'Bus': '#e69a24', 'Bicycle': '#e64caa',
          'Motorbike': '#219dd1', 'Aeroplane': '#9270df'}
BG = '#101923'
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]


def box_corners(box):
    template = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                         [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]]) / 2
    c, s = np.cos(box[6]), np.sin(box[6])
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return template * box[3:6] @ rotation.T + box[:3]


def project_box(corners, intrinsic, camera_to_world):
    camera = (corners - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    segments = []
    for i, j in EDGES:
        a, b = camera[i].copy(), camera[j].copy()
        if a[2] < .1 and b[2] < .1:
            continue
        if a[2] < .1:
            a += (b - a) * ((.1 - a[2]) / (b[2] - a[2]))
        if b[2] < .1:
            b += (a - b) * ((.1 - b[2]) / (a[2] - b[2]))
        projected = np.stack([a, b]) @ intrinsic.T
        uv = projected[:, :2] / projected[:, 2:3]
        assert np.isfinite(uv).all()
        segments.append(uv.tolist())
    return segments


def font(size):
    return ImageFont.truetype('DejaVuSans.ttf', size)


def overlay(source, records):
    image = source.copy()
    draw = ImageDraw.Draw(image)
    occupied = []
    for record in reversed(records):
        for segment in record['segments']:
            draw.line([tuple(p) for p in segment], fill=record['color'], width=3)
    for record in records:
        uv = np.asarray(record['segments']).reshape(-1, 2)
        if not len(uv) or uv[:, 0].max() < 0 or uv[:, 0].min() >= image.width or uv[:, 1].max() < 0 or uv[:, 1].min() >= image.height:
            continue
        label = '%s %s %.2f' % (record['id'], record['name'], record['score'])
        f = font(17)
        bounds = draw.textbbox((0, 0), label, font=f)
        width, height = bounds[2] - bounds[0] + 12, bounds[3] - bounds[1] + 10
        x = int(np.clip(uv[:, 0].min(), 2, image.width - width - 2))
        y = int(np.clip(uv[:, 1].min() - height, 2, image.height - height - 2))
        for _ in range(25):
            collision = any(x < a + w and x + width > a and y < b + h and y + height > b
                            for a, b, w, h in occupied)
            if not collision:
                break
            y = (y + height + 2) % max(1, image.height - height)
        occupied.append((x, y, width, height))
        draw.rounded_rectangle([x, y, x + width, y + height], radius=3, fill=BG)
        draw.text((x + 6, y + 4 - bounds[1]), label, font=f, fill=record['color'])
    return image


def point_plot(points, records, camera_to_world, output, frame, threshold, focus=False):
    with plt.rc_context({'text.color': '#eef3f8', 'axes.labelcolor': '#bcc9d5',
                         'xtick.color': '#acbdce', 'ytick.color': '#acbdce',
                         'axes.edgecolor': '#62768b', 'font.size': 11}):
        fig = plt.figure(figsize=(12.8, 9.6), facecolor=BG)
        ax = fig.add_subplot(111, projection='3d', facecolor=BG)
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c='#b9c9d8',
                   s=1.8, alpha=.4, depthshade=False, linewidths=0)
        for record in records:
            corners = np.asarray(record['corners'])
            for i, j in EDGES:
                c = corners[[i, j]]
                ax.plot(c[:, 0], c[:, 1], c[:, 2], color=record['color'], linewidth=1.7)
            top = corners[4:].mean(0)
            ax.text(*top, record['id'], color=record['color'], fontsize=9)
        lo, hi = np.array([-16., -16., -2.]), np.array([16., 16., 6.])
        if focus and records:
            corners = np.concatenate([np.asarray(r['corners']) for r in records])
            lo = corners.min(0) - [1.5, 1.5, .6]
            hi = corners.max(0) + [1.5, 1.5, .6]
            lo[2] = min(lo[2], -.5)
        visible = ((points[:, :3] >= lo) & (points[:, :3] <= hi)).all(1).sum()
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]),
               xlabel='World x (m)', ylabel='World y (m)', zlabel='World z (m)')
        ax.set_box_aspect(hi - lo)
        camera = camera_to_world[:3, 3]
        ax.view_init(elev=28, azim=float(np.degrees(np.arctan2(camera[1], camera[0]))))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.063, .098, .137, 1))
            axis._axinfo['grid']['color'] = (.5, .6, .7, .13)
        ax.set_title(('Point-cloud detail: %s/%s input points in view' % (format(visible, ','), format(len(points), ',')))
                     if focus else ('Full input: %s points + %d predicted 3D boxes' %
                                    (format(len(points), ','), len(records))), fontsize=16, pad=0)
        fig.text(.5, .055, 'Same box IDs and class colors as the image | confidence >= %.2f' % threshold,
                 ha='center', color='#bcc9d5', fontsize=11)
        fig.subplots_adjust(left=0, right=1, bottom=.07, top=.96)
        fig.savefig(output, dpi=100, facecolor=BG)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--plotly-js', required=True, type=Path,
                        help='Existing local Plotly JavaScript bundle, copied into the offline gallery')
    args = parser.parse_args()
    data, out = args.data_root.resolve(), args.output.resolve()
    manifest = json.loads((out / 'manifest.json').read_text())
    with (out / 'predictions.pkl').open('rb') as handle:
        predictions = pickle.load(handle)
    assert [str(p['frame_id']) for p in predictions] == manifest['frame_ids']
    with (data / 'dyn_infos_val.pkl').open('rb') as handle:
        by_id = {i['frame_id']: i for i in pickle.load(handle)}
    source = Path(json.loads((data / 'conversion.json').read_text())['source_root'])
    threshold = manifest['score_threshold']
    scene_data, thumbnails = [], []
    for det in predictions:
        frame = str(det['frame_id'])
        info = by_id[frame]
        annotation = json.loads((data / 'annotations' / (frame + '.json')).read_text())
        with Image.open(source / annotation['source_rgb']) as im:
            rgb = im.convert('RGB')
        rgb.save(out / (frame + '_rgb.jpg'), quality=96)
        with np.load(data / 'depth' / (frame + '.npz')) as z:
            intrinsic = z['intrinsic'].astype(np.float64)
            transform = z['camera_to_world'].copy()
            h, w = z['depth_z_m'].shape
            chosen = z['point_pixel_indices'].copy()
        # Depth was resized without a crop; rescale its calibrated K to native RGB.
        intrinsic = np.diag([rgb.width / w, rgb.height / h, 1]) @ intrinsic
        points = np.load(data / 'points' / (frame + '.npy'))
        assert points.shape == (info['num_points'], 4) and np.all(points[:, 3] == 0)
        camera_points = (points[:, :3] - transform[:3, 3]) @ transform[:3, :3]
        uv = camera_points @ intrinsic.T
        uv = uv[:, :2] / uv[:, 2:3]
        expected = np.column_stack([(chosen % w + .5) * rgb.width / w,
                                    (chosen // w + .5) * rgb.height / h])
        assert np.max(np.abs(uv - expected)) < .01, 'Point/RGB calibration mismatch'
        records = []
        for index in np.argsort(-det['score'], kind='stable'):
            box = det['boxes_lidar'][index]
            corners = box_corners(box)
            name = str(det['name'][index])
            records.append({'id': 'P%d' % (len(records) + 1), 'name': name,
                            'score': float(det['score'][index]), 'box': box.tolist(),
                            'corners': corners.tolist(), 'color': COLORS[name],
                            'segments': project_box(corners, intrinsic, transform)})
        shown = [r for r in records if r['score'] >= threshold]
        gt = []
        for j, (name, box, count) in enumerate(zip(info['annos']['name'], info['annos']['gt_boxes_lidar'],
                                                  info['annos']['num_points_in_gt'])):
            corners = box_corners(box)
            gt.append({'id': 'G%d' % (j + 1), 'name': str(name), 'score': 1.,
                       'corners': corners.tolist(), 'color': '#eeeeee', 'points_inside': int(count),
                       'segments': project_box(corners, intrinsic, transform)})
        camera = overlay(rgb, shown)
        camera.save(out / (frame + '_image_predictions.png'))
        cloud_path = out / (frame + '_pointcloud_predictions.png')
        point_plot(points, shown, transform, cloud_path, frame, threshold)
        detail_path = out / (frame + '_pointcloud_detail.png')
        point_plot(points, shown, transform, detail_path, frame, threshold, focus=True)
        canvas = Image.new('RGB', (2560, 1120), BG)
        canvas.paste(camera, (0, 70))
        with Image.open(detail_path) as cloud:
            canvas.paste(cloud, (1280, 70))
        draw = ImageDraw.Draw(canvas)
        draw.text((28, 18), 'LION Mamba | DynSuperCLEVR | frame %s | step %s' %
                  (frame, format(manifest['optimizer_steps'], ',')), font=font(27), fill='white')
        draw.text((28, 1045), 'RGB image: predicted 3D boxes projected through the calibrated camera', font=font(22), fill='#bdcddd')
        x = 28
        for name, color in COLORS.items():
            draw.text((x, 1081), name, font=font(20), fill=color)
            x += 175
        draw.text((1320, 1081), 'Predictions only | zoomed to boxes | matching IDs P1, P2, ...', font=font(20), fill='#bdcddd')
        canvas.save(out / (frame + '_paired.png'))
        thumb = canvas.copy()
        thumb.thumbnail((1280, 560))
        thumbnails.append(thumb)
        scene_data.append({'frame_id': frame, 'rgb': frame + '_rgb.jpg', 'width': rgb.width, 'height': rgb.height,
                           'points': points[:, :3].astype(float).tolist(), 'predictions': records, 'ground_truth': gt,
                           'camera_position': transform[:3, 3].tolist(), 'paired_image': frame + '_paired.png',
                           'predictions_shown': len(shown), 'points_count': len(points),
                           'image_projection_max_error_pixels': float(np.max(np.abs(uv - expected)))})
        print(frame, 'rendered:', len(shown), 'boxes,', len(points), 'input points', flush=True)
    overview = Image.new('RGB', (1280, 560 * len(thumbnails)), BG)
    for j, thumb in enumerate(thumbnails):
        overview.paste(thumb, (0, j * 560))
    overview.save(out / 'overview.jpg', quality=94)
    shutil.copy2(args.plotly_js, out / 'plotly.min.js')
    payload = {'manifest': manifest, 'scenes': scene_data, 'colors': COLORS, 'edges': EDGES}
    (out / 'viewer_data.json').write_text(json.dumps(payload, separators=(',', ':')) + '\n')
    template = Path(__file__).with_name('dynsuperclevr_viewer.html').read_text()
    (out / 'index.html').write_text(template.replace('__DATA__', json.dumps(payload, separators=(',', ':')).replace('</', '<\\/')))
    manifest['status'] = 'complete'
    manifest['render_completed_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['data_root'] = str(data)
    manifest['prediction_sha256'] = hashlib.sha256((out / 'predictions.pkl').read_bytes()).hexdigest()
    manifest['frames'] = [{k: v for k, v in scene.items() if k not in ('points', 'predictions', 'ground_truth', 'camera_position')}
                          for scene in scene_data]
    manifest['notes'] = ['Static RGB and point-cloud views use exactly the same predicted boxes at confidence >= 0.1.',
                         'All stored input points are supplied to the renderer; no geometric corrections, RGB features or object-point filtering are applied.',
                         'Paired PNGs use a closer view encompassing all shown predicted boxes; full-cloud PNGs and the interactive viewer retain the full model ROI.',
                         'GT boxes are optional in the interactive viewer and hidden by default.',
                         'Interactive viewer includes locally bundled Plotly; no CDN/network is needed.',
                         'Static point-cloud axes span the model ROI; the interactive view supports zoom and rotation.']
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Gallery:', out / 'index.html', flush=True)


if __name__ == '__main__':
    main()
