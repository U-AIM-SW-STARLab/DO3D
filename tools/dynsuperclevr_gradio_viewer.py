#!/usr/bin/env python3
"""Gradio viewer for DynSuperCLEVR ground truth and LION inference results.

Dataset mode shows GT boxes for any train/val frame. Inference mode loads a
result.pkl written by evaluate_dynsuperclevr.py (val split only) and shows GT
and predicted boxes together, each prediction matched to GT the same way the
AP metric does: per class, highest score first, greedy one-to-one by 3D IoU.
View modes: the RGB image with boxes projected through the calibrated camera,
3D boxes alone, or 3D boxes inside the DA3-lifted colored point cloud (the same
cloud run_view_dynsuperclevr_browser.sh shows). Play steps through the scene's
frames in any mode; "Render MP4" encodes the whole scene's 2D view as a video.
No model inference is run here.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import pickle
import socket
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_dynsuperclevr_predictions import COLORS, EDGES, box_corners, project_box

TOOLS = Path(__file__).resolve().parent
DATA_ROOT = TOOLS.parent / 'data'
GT_2D = '#ffffff'
LABEL_BG = '#101923'
MATCH_IOU = (.25, .5)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_path', type=Path,
                        default=DATA_ROOT / 'dynsuperclevr')
    parser.add_argument('--source_path', type=Path, default=DATA_ROOT / 'DynSuperCLEVR',
                        help='Native dataset root containing videos/frames/')
    parser.add_argument('--results_root', type=Path, default=TOOLS.parent / 'output',
                        help='Searched for */result.pkl from evaluate_dynsuperclevr.py')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, help='Defaults to a free port chosen by the OS')
    parser.add_argument('--share', action='store_true', help='Create a public gradio.live link')
    return parser.parse_args()


ARGS = parse_args() if __name__ == '__main__' else None


# ----------------------------------------------------------------------------- data

@lru_cache(maxsize=None)
def infos(split):
    with (ARGS.data_path / ('dyn_infos_%s.pkl' % split)).open('rb') as handle:
        return {str(i['frame_id']): i for i in pickle.load(handle)}


@lru_cache(maxsize=None)
def scenes(split):
    result = {}
    for frame in infos(split):
        result.setdefault(frame.split('_')[0], []).append(frame)
    return {scene: sorted(frames) for scene, frames in sorted(result.items())}


def result_files():
    files = sorted(ARGS.results_root.glob('*/result.pkl'), key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p.parent.relative_to(ARGS.results_root)) for p in files]


@lru_cache(maxsize=4)
def predictions(run):
    with (ARGS.results_root / run / 'result.pkl').open('rb') as handle:
        return {str(p['frame_id']): p for p in pickle.load(handle)}


def run_summary(run):
    if not run:
        return ''
    folder = ARGS.results_root / run
    lines = []
    report = folder / 'metrics.json'
    if report.is_file():
        meta = json.loads(report.read_text())
        ckpt = meta.get('checkpoint', {})
        lines.append('**Checkpoint:** `%s`  (step %s)' % (Path(ckpt.get('source', '?')).name,
                                                          ckpt.get('optimizer_steps')))
        lines.append('**Frames:** %s  **Score threshold:** %s' % (meta.get('frames'), meta.get('score_threshold')))
    table = folder / 'metrics.txt'
    if table.is_file():
        lines.append('```\n' + table.read_text().rstrip() + '\n```')
    return '\n\n'.join(lines)


def load_cloud(frame):
    with np.load(ARGS.data_path / 'points' / (frame + '.npz')) as cloud:
        return cloud['xyz'].copy(), cloud['rgb'].copy()


def load_camera(frame):
    sid, fi = map(int, frame.split('_'))
    rgb_path = ARGS.source_path / 'videos/frames' / ('super_clevr_%d' % sid) / ('rgba_%05d.png' % fi)
    with Image.open(rgb_path) as im:
        image = im.convert('RGB')
    with np.load(ARGS.data_path / 'depth' / (frame + '.npz')) as z:
        h, w = z['depth_z_m'].shape
        # Depth was resized without a crop; rescale its intrinsics to native RGB.
        intrinsic = np.diag([image.width / w, image.height / h, 1.]) @ z['intrinsic'].astype(np.float64)
        c2w = z['camera_to_world'].astype(np.float64)
    return image, intrinsic, c2w


# ----------------------------------------------------------------------- matching

def _clip(subject, a, b):
    """Clip convex polygon `subject` by the half-plane left of edge a->b."""
    def side(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    out = []
    for i in range(len(subject)):
        p, q = subject[i], subject[(i + 1) % len(subject)]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if sp * sq < 0:
            out.append(p + (q - p) * (sp / (sp - sq)))
    return out


def _footprint(box):
    return box_corners(box)[:4, :2][::-1]  # counter-clockwise


def iou3d(a, b):
    """Exact upright-box 3D IoU (yaw about +z), same definition as the AP metric."""
    poly = list(_footprint(a))
    clip = _footprint(b)
    for i in range(4):
        if not poly:
            break
        poly = _clip(poly, clip[i], clip[(i + 1) % 4])
    if len(poly) < 3:
        return 0.
    p = np.asarray(poly)
    area = .5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
    height = max(0., min(a[2] + a[5] / 2, b[2] + b[5] / 2) - max(a[2] - a[5] / 2, b[2] - b[5] / 2))
    inter = area * height
    union = np.prod(a[3:6]) + np.prod(b[3:6]) - inter
    return float(inter / max(union, 1e-8))


def match(gt_boxes, gt_names, det_boxes, det_names, threshold):
    """Same rule as evaluate_detections: per class, predictions in score order
    (det_* are already score-sorted) take the unmatched GT with the highest IoU,
    and count as TP only if that IoU >= threshold (the GT is then consumed).

    Returns {pred index: (gt index, iou)} for true positives.
    """
    tp = {}
    for name in set(det_names):
        gi = [i for i, n in enumerate(gt_names) if n == name]
        used = set()
        for d in (i for i, n in enumerate(det_names) if n == name):
            free = [g for g in gi if g not in used]
            if not free:
                continue
            ious = [iou3d(det_boxes[d], gt_boxes[g]) for g in free]
            k = int(np.argmax(ious))
            if ious[k] >= threshold:
                tp[d] = (free[k], ious[k])
                used.add(free[k])
    return tp


# --------------------------------------------------------------------------- records

def build_records(split, frame, run, threshold):
    info = infos(split)[frame]
    annos = info['annos']
    gt_boxes = np.asarray(annos['gt_boxes_lidar'], dtype=np.float64)
    gt_names = [str(n) for n in annos['name']]
    gt = [{'id': 'G%d' % (i + 1), 'name': gt_names[i], 'box': gt_boxes[i],
           'points': int(annos['num_points_in_gt'][i]), 'iou': None, 'match': None}
          for i in range(len(gt_boxes))]
    preds = []
    if run:
        det = predictions(run).get(frame)
        if det is None:
            raise ValueError('Frame %s has no prediction in %s (inference results cover the val split only)'
                             % (frame, run))
        scores = np.asarray(det['score'], dtype=np.float64)
        keep = [i for i in np.argsort(-scores, kind='stable') if scores[i] >= threshold]
        boxes = [np.asarray(det['boxes_lidar'][i], dtype=np.float64) for i in keep]
        names = [str(det['name'][i]) for i in keep]
        tp = {t: match(gt_boxes, gt_names, boxes, names, t) for t in MATCH_IOU}
        for j, (box, name) in enumerate(zip(boxes, names)):
            same = [g for g, n in enumerate(gt_names) if n == name]
            ious = [iou3d(box, gt_boxes[g]) for g in same]
            hit = next((tp[t][j] for t in sorted(MATCH_IOU, reverse=True) if j in tp[t]), None)
            if hit is None and same:  # FP: report the closest same-class GT for context
                k = int(np.argmax(ious))
                hit = (same[k], ious[k])
            result = next(('TP@%.2f' % t for t in sorted(MATCH_IOU, reverse=True) if j in tp[t]),
                          'FP' if same else 'FP (no %s GT)' % name)
            preds.append({'id': 'P%d' % (j + 1), 'name': name, 'score': float(scores[keep[j]]),
                          'box': box, 'iou': hit[1] if hit else 0., 'result': result,
                          'match': gt[hit[0]]['id'] if hit else None})
        for t in sorted(MATCH_IOU, reverse=True):
            for j, (g, iou) in tp[t].items():
                gt[g]['tp'] = gt[g].get('tp') or 'P%d @%.2f' % (j + 1, t)
                gt[g]['iou'] = max(gt[g]['iou'] or 0., iou)
    return gt, preds


def tables(gt, preds, run):
    gt_rows = [[g['id'], g['name'], g['points'], g.get('tp') or ('missed' if run else ''),
                '' if g['iou'] is None else round(g['iou'], 3)] for g in gt]
    pred_rows = [[p['id'], p['name'], round(p['score'], 3), p['match'] or '-', round(p['iou'], 3),
                  p['result']] for p in preds]
    return gt_rows, pred_rows


def frame_summary(split, frame, gt, preds, run):
    info = infos(split)[frame]
    text = '**Frame `%s`** | split **%s** | scene %s, frame index %s | %s input points | %d GT boxes' % (
        frame, split, info['scene_id'], info['frame_index'], format(int(info['num_points']), ','), len(gt))
    if run:
        parts = []
        for t in MATCH_IOU:
            tp = sum(1 for p in preds if p['result'].startswith('TP') and float(p['result'][3:]) >= t)
            prec = tp / len(preds) if preds else 0.
            rec = tp / len(gt) if gt else 0.
            parts.append('IoU>=%.2f: TP %d, precision %.2f, recall %.2f' % (t, tp, prec, rec))
        text += '\n\n**%d predictions shown** | ' % len(preds) + ' | '.join(parts)
    return text


# ------------------------------------------------------------------------- rendering

def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def render_2d(image, intrinsic, c2w, gt, preds, show_gt, show_pred):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    items = []
    if show_gt:
        items += [(g, GT_2D, 2, '%s %s' % (g['id'], g['name'])) for g in gt]
    if show_pred:
        items += [(p, COLORS.get(p['name'], '#ff0000'), 3,
                   '%s %s %.2f | IoU %.2f' % (p['id'], p['name'], p['score'], p['iou'])) for p in preds]
    projected = []
    for record, color, width, label in items:
        segments = project_box(box_corners(record['box']), intrinsic, c2w)
        for segment in segments:
            if color == GT_2D:  # dark outline keeps white GT visible on bright scenes
                draw.line([tuple(pt) for pt in segment], fill='#000000', width=width + 2)
            draw.line([tuple(pt) for pt in segment], fill=color, width=width)
        projected.append((segments, color, label))
    f = font(15)
    occupied = []
    for segments, color, label in projected:
        uv = np.asarray(segments).reshape(-1, 2)
        if (not len(uv) or uv[:, 0].max() < 0 or uv[:, 0].min() >= image.width
                or uv[:, 1].max() < 0 or uv[:, 1].min() >= image.height):
            continue
        bounds = draw.textbbox((0, 0), label, font=f)
        w, h = bounds[2] - bounds[0] + 10, bounds[3] - bounds[1] + 8
        x = int(np.clip(uv[:, 0].min(), 2, image.width - w - 2))
        y = int(np.clip(uv[:, 1].min() - h, 2, image.height - h - 2))
        for _ in range(25):
            if not any(x < a + aw and x + w > a and y < b + bh and y + h > b for a, b, aw, bh in occupied):
                break
            y = (y + h + 2) % max(1, image.height - h)
        occupied.append((x, y, w, h))
        draw.rounded_rectangle([x, y, x + w, y + h], radius=3, fill=LABEL_BG)
        draw.text((x + 5, y + 4 - bounds[1]), label, font=f, fill=color)
    return image


def box_trace(go, record, color, dash, name, hover):
    corners = box_corners(record['box'])
    seg = [[], [], []]
    for i, j in EDGES:
        for axis in range(3):
            seg[axis].extend([corners[i, axis], corners[j, axis], None])
    seg = [[None if v is None else float(v) for v in axis] for axis in seg]
    return go.Scatter3d(x=seg[0], y=seg[1], z=seg[2], mode='lines', name=name,
                        line=dict(color=color, width=5, dash=dash), hovertext=hover, hoverinfo='text')


def render_3d(cloud, gt, preds, show_gt, show_pred, background, point_size):
    """cloud is (xyz, rgb) for the DA3 mode or None for boxes only.

    Every array goes in as a plain list: Gradio 4.44 bundles plotly.js 2.10, which
    cannot decode the base64 'bdata' arrays plotly>=6 writes for numpy input and
    silently drops those traces.
    """
    import plotly.graph_objects as go
    dark = background == 'Black'
    bg, fg, grid = ('#000000', '#e6e6e6', '#333333') if dark else ('#ffffff', '#222222', '#dddddd')
    gt_color = '#ffffff' if dark else '#000000'
    data = []
    if cloud is not None:
        # Plain dict + _validate=False: validating ~90k color strings takes ~3 s per frame.
        xyz = np.round(cloud[0].astype(np.float64), 3)
        data.append(dict(
            type='scatter3d', x=xyz[:, 0].tolist(), y=xyz[:, 1].tolist(), z=xyz[:, 2].tolist(),
            mode='markers', name='DA3 point cloud (%s pts)' % format(len(xyz), ','), hoverinfo='skip',
            marker=dict(size=point_size, color=['rgb(%d,%d,%d)' % tuple(c) for c in cloud[1]], opacity=1)))
    fig = go.Figure(dict(data=data), _validate=False)
    if show_gt:
        for g in gt:
            fig.add_trace(box_trace(go, g, gt_color, 'dash', '%s %s (GT)' % (g['id'], g['name']),
                                    '%s %s GT | %d pts' % (g['id'], g['name'], g['points'])))
    if show_pred:
        for p in preds:
            label = '%s %s %.2f | IoU %.2f' % (p['id'], p['name'], p['score'], p['iou'])
            fig.add_trace(box_trace(go, p, COLORS.get(p['name'], '#ff0000'), 'solid', label,
                                    label + (' -> %s' % p['match'] if p['match'] else ' (no GT)')))
            top = box_corners(p['box'])[4:].mean(0)
            fig.add_trace(go.Scatter3d(x=[float(top[0])], y=[float(top[1])], z=[float(top[2]) + .15], mode='text',
                                       text=[p['id']], textfont=dict(color=COLORS.get(p['name']), size=13),
                                       showlegend=False, hoverinfo='skip'))
    axis = dict(showbackground=False, gridcolor=grid, zerolinecolor=grid, color=fg)
    fig.update_layout(
        paper_bgcolor=bg, plot_bgcolor=bg, font=dict(color=fg), height=720,
        margin=dict(l=0, r=0, t=0, b=0), uirevision='keep-camera',
        scene=dict(bgcolor=bg, aspectmode='data', dragmode='orbit',
                   xaxis=dict(title='x (m)', **axis), yaxis=dict(title='y (m)', **axis),
                   zaxis=dict(title='z (m)', **axis),
                   camera=dict(up=dict(x=0, y=0, z=1), eye=dict(x=1.3, y=-1.3, z=.9))),
        legend=dict(x=0, y=1, bgcolor='rgba(0,0,0,.4)' if dark else 'rgba(255,255,255,.7)'))
    return fig


# ------------------------------------------------------------------------------ video

def render_scene_video(split, frames, run, threshold, show_gt, show_pred, fps, progress=None):
    """Encode the 2D overlay of every frame in `frames` as a browser-playable H.264 MP4."""
    target = Path(tempfile.mkdtemp(prefix='dynsuperclevr_video_')) / ('scene_%s_%s.mp4' % (
        frames[0].split('_')[0], 'pred' if run else 'gt'))
    encoder = None
    try:
        for k, frame in enumerate(frames):
            gt, preds = build_records(split, frame, run, threshold)
            image = render_2d(*load_camera(frame), gt, preds, show_gt, show_pred)
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle([8, 8, 170, 34], radius=4, fill=LABEL_BG)
            draw.text((16, 12), frame, font=font(17), fill='#ffffff')
            if encoder is None:
                w, h = image.width // 2 * 2, image.height // 2 * 2
                encoder = subprocess.Popen(
                    ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                     '-s', '%dx%d' % (w, h), '-r', str(fps), '-i', '-', '-c:v', 'libx264',
                     '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(target)],
                    stdin=subprocess.PIPE)
            encoder.stdin.write(np.asarray(image, dtype=np.uint8)[:h, :w].tobytes())
            if progress is not None:
                progress((k + 1) / len(frames), desc='Rendering %s' % frame)
    finally:
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg failed while writing %s' % target)
    return str(target)


# --------------------------------------------------------------------------------- UI

MODES = ['2D image', '3D (boxes only)', '3D + DA3 point cloud']


def build_ui():
    import gradio as gr

    runs = result_files()
    first_scene = next(iter(scenes('val')))

    def frames_for(split, scene):
        return scenes(split).get(scene, [])

    def records(source, split, frame, run, threshold):
        run = run if source == 'Inference result' else None
        if run and split != 'val':
            raise gr.Error('Inference results exist for the val split only.')
        return run, build_records(split, frame, run, threshold)

    def view(source, split, scene, frame, run, mode, background, threshold, show_gt, show_pred, point_size):
        if not frame:
            return [gr.update()] * 5
        run, (gt, preds) = records(source, split, frame, run, threshold)
        gt_rows, pred_rows = tables(gt, preds, run)
        image_out = plot_out = None
        if mode == MODES[0]:
            image_out = render_2d(*load_camera(frame), gt, preds, show_gt, show_pred)
        else:
            cloud = load_cloud(frame) if mode == MODES[2] else None
            plot_out = render_3d(cloud, gt, preds, show_gt, show_pred, background, point_size)
        return (gr.update(value=image_out, visible=mode == MODES[0]),
                gr.update(value=plot_out, visible=mode != MODES[0]),
                frame_summary(split, frame, gt, preds, run), gt_rows,
                gr.update(value=pred_rows, visible=bool(run)))

    def on_source(source, split, run):
        inference = source == 'Inference result'
        if inference and not runs:
            raise gr.Error('No */result.pkl found under %s' % ARGS.results_root)
        return (gr.update(value='val' if inference else split, interactive=not inference),
                gr.update(visible=inference), gr.update(visible=inference),
                gr.update(visible=inference), run_summary(run) if inference else '')

    def on_split(split):
        scene_list = list(scenes(split))
        return gr.update(choices=scene_list, value=scene_list[0])

    def on_scene(split, scene):
        frames = frames_for(split, scene)
        return gr.update(choices=frames, value=frames[0] if frames else None)

    def step(split, scene, frame, delta):
        frames = frames_for(split, scene)
        if not frames:
            return gr.update()
        i = frames.index(frame) if frame in frames else 0
        return frames[(i + delta) % len(frames)]

    def jump(split, frame_id):
        frame_id = (frame_id or '').strip()
        if not frame_id:
            gr.Warning('Type a frame ID first, e.g. 1050_00040')
            return gr.update(), gr.update()
        if frame_id not in infos(split):
            gr.Warning('Frame %s is not in the %s split' % (frame_id, split))
            return gr.update(), gr.update()
        scene = frame_id.split('_')[0]
        return gr.update(value=scene), gr.update(choices=frames_for(split, scene), value=frame_id)

    def toggle_play(playing, fps):
        playing = not playing
        return (playing, gr.Timer(value=1. / fps, active=playing),
                gr.update(value='⏸ Pause' if playing else '▶ Play'))

    def set_fps(fps, playing):
        return gr.Timer(value=1. / fps, active=playing)

    def make_video(source, split, scene, run, threshold, show_gt, show_pred, fps, progress=gr.Progress()):
        run = run if source == 'Inference result' else None
        if run and split != 'val':
            raise gr.Error('Inference results exist for the val split only.')
        return render_scene_video(split, frames_for(split, scene), run, threshold, show_gt, show_pred,
                                  int(fps), progress)

    with gr.Blocks(title='DynSuperCLEVR Viewer') as demo:
        gr.Markdown('## DynSuperCLEVR viewer: ground truth and LION predictions')
        playing = gr.State(False)
        timer = gr.Timer(value=.5, active=False)
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                source = gr.Radio(['Dataset (GT)', 'Inference result'], value='Dataset (GT)', label='Source')
                run = gr.Dropdown(runs, value=runs[0] if runs else None, label='Evaluation run (result.pkl)',
                                  visible=False)
                split = gr.Radio(['train', 'val'], value='val', label='Split')
                scene = gr.Dropdown(list(scenes('val')), value=first_scene, label='Scene')
                frame = gr.Dropdown(frames_for('val', first_scene), value=frames_for('val', first_scene)[0],
                                    label='Frame')
                with gr.Row():
                    prev_btn = gr.Button('◀ Prev')
                    play_btn = gr.Button('▶ Play', variant='primary')
                    next_btn = gr.Button('Next ▶')
                fps = gr.Slider(1, 10, value=2, step=1, label='Playback speed (frames/s)',
                                info='Play steps through this scene in the current view mode; '
                                     '3D modes render more slowly, so frames may be skipped.')
                with gr.Row():
                    frame_id = gr.Textbox(placeholder='e.g. 1050_00040', label='Go to frame ID', scale=3)
                    go_btn = gr.Button('Go', scale=1)
                mode = gr.Radio(MODES, value=MODES[0], label='View mode')
                background = gr.Radio(['White', 'Black'], value='White', label='3D background')
                point_size = gr.Slider(.5, 4, value=1.5, step=.5, label='3D point size')
                show_gt = gr.Checkbox(True, label='Show GT boxes (white in 2D, dashed black/white in 3D)')
                show_pred = gr.Checkbox(True, label='Show predicted boxes (class colors)', visible=False)
                threshold = gr.Slider(0, 1, value=.3, step=.05, label='Prediction score threshold',
                                      visible=False)
            with gr.Column(scale=3):
                summary = gr.Markdown()
                image = gr.Image(type='pil', label='RGB with projected 3D boxes', show_label=True)
                plot = gr.Plot(label='3D view', visible=False)
                with gr.Row():
                    gt_table = gr.Dataframe(headers=['GT', 'Class', 'Points in box', 'Matched pred', 'IoU'],
                                            label='Ground truth', interactive=False)
                    pred_table = gr.Dataframe(headers=['Pred', 'Class', 'Score', 'Matched GT', 'IoU', 'Result'],
                                              label='Predictions (TP@t: 3D IoU >= t with a same-class GT)',
                                              interactive=False, visible=False)
                with gr.Accordion('Scene video (MP4, 2D view)', open=False):
                    video_fps = gr.Slider(1, 30, value=10, step=1, label='Video frame rate')
                    video_btn = gr.Button('Render MP4 of this scene')
                    video = gr.Video(label='Scene video', autoplay=True)
                run_info = gr.Markdown()

        inputs = [source, split, scene, frame, run, mode, background, threshold, show_gt, show_pred, point_size]
        outputs = [image, plot, summary, gt_table, pred_table]
        source.change(on_source, [source, split, run], [split, run, show_pred, threshold, run_info])
        run.change(run_summary, run, run_info)
        split.change(on_split, split, scene)
        scene.change(on_scene, [split, scene], frame)
        prev_btn.click(lambda s, c, f: step(s, c, f, -1), [split, scene, frame], frame)
        next_btn.click(lambda s, c, f: step(s, c, f, 1), [split, scene, frame], frame)
        play_btn.click(toggle_play, [playing, fps], [playing, timer, play_btn])
        fps.release(set_fps, [fps, playing], timer)
        timer.tick(lambda s, c, f: step(s, c, f, 1), [split, scene, frame], frame,
                   trigger_mode='always_last', show_progress='hidden')
        go_btn.click(jump, [split, frame_id], [scene, frame])
        frame_id.submit(jump, [split, frame_id], [scene, frame])
        # always_last drops frames that arrive while one is still rendering (keeps playback live)
        frame.change(view, inputs, outputs, trigger_mode='always_last', show_progress='hidden')
        for control in [run, mode, background, show_gt, show_pred, source]:
            control.change(view, inputs, outputs)
        for control in [threshold, point_size]:
            control.release(view, inputs, outputs)
        video_btn.click(make_video, [source, split, scene, run, threshold, show_gt, show_pred, video_fps], video)
        demo.load(view, inputs, outputs)
    return demo


def main():
    for path in [ARGS.data_path / 'dyn_infos_val.pkl', ARGS.source_path / 'videos/frames']:
        if not path.exists():
            raise FileNotFoundError(path)
    print('Data: %s\nRGB:  %s\nRuns: %s' % (ARGS.data_path, ARGS.source_path, ARGS.results_root), flush=True)
    port = ARGS.port
    if port is None:
        with socket.socket() as probe:
            probe.bind((ARGS.host, 0))
            port = probe.getsockname()[1]
    print('Forward port %d in your IDE, then open http://localhost:%d/' % (port, port), flush=True)
    build_ui().queue().launch(server_name=ARGS.host, server_port=port, share=ARGS.share)


if __name__ == '__main__':
    main()
