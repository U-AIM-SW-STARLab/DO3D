#!/usr/bin/env python3
"""View one colored cloud and GT boxes with Open3D or export interactive HTML.

Cloud: NPZ with xyz float32[N, 3] and rgb uint8[N, 3].
Boxes: a DynSuperCLEVR info pickle selected by frame ID, or a standalone
NPY array[M, 7] containing x, y, z, length, width, height, yaw (world meters,
Z-up, yaw in radians). No checkpoint or model inference is required.
Use --html scene.html on a server without DISPLAY. This exports a single
Plotly scene with bundled JavaScript; the desktop mode still uses LION's
original Open3D draw_scenes function.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import pickle
import sys

import numpy as np


def load_scene(points_path, boxes_path, frame):
    with np.load(points_path) as cloud:
        xyz = cloud['xyz'].copy()
        rgb = cloud['rgb'].copy()
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
            or rgb.shape != xyz.shape or rgb.dtype != np.uint8
            or not np.isfinite(xyz).all()):
        raise ValueError('Expected finite XYZ [N, 3] and uint8 RGB [N, 3]')

    if boxes_path.suffix == '.npy':
        boxes = np.load(boxes_path)
    elif boxes_path.suffix == '.pkl':
        with boxes_path.open('rb') as handle:
            info = next((item for item in pickle.load(handle)
                         if str(item['frame_id']) == frame), None)
        if info is None:
            raise ValueError(f'Frame {frame} is not present in {boxes_path}')
        boxes = info['annos']['gt_boxes_lidar']
    else:
        raise ValueError('--boxes must be a DynSuperCLEVR .pkl or an M x 7 .npy')
    boxes = np.asarray(boxes, dtype=np.float32)
    if (boxes.ndim != 2 or boxes.shape[1] != 7 or not np.isfinite(boxes).all()
            or np.any(boxes[:, 3:6] <= 0)):
        raise ValueError('Expected finite boxes [M, 7] with positive dimensions')
    return xyz, rgb.astype(np.float32) / 255., boxes


def browser_figure(xyz, colors, boxes):
    """Keep every input point and draw upright GT boxes in the same world frame."""
    import plotly.graph_objects as go

    rgb = np.rint(colors * 255).astype(np.uint8)
    figure = go.Figure(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode='markers',
        marker=dict(size=1.5, color=['#%02x%02x%02x' % tuple(c) for c in rgb],
                    opacity=1),
        name='Point cloud', hoverinfo='skip',
    ))
    template = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                         [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]]) / 2
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for index, box in enumerate(boxes):
        c, s = np.cos(box[6]), np.sin(box[6])
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        corners = template * box[3:6] @ rotation.T + box[:3]
        segments = [[], [], []]
        for start, end in edges:
            for axis in range(3):
                segments[axis].extend([corners[start, axis], corners[end, axis], None])
        figure.add_trace(go.Scatter3d(
            x=segments[0], y=segments[1], z=segments[2], mode='lines',
            line=dict(color='#0000ff', width=4), name=f'GT {index + 1}',
            hoverinfo='name',
        ))
    axis_style = dict(showbackground=False, gridcolor='#333333', zerolinecolor='#555555')
    figure.update_layout(
        template='plotly_dark', paper_bgcolor='#000000', margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(bgcolor='#000000', aspectmode='data', dragmode='orbit',
                   xaxis=dict(title='x (m)', **axis_style),
                   yaxis=dict(title='y (m)', **axis_style),
                   zaxis=dict(title='z (m)', **axis_style),
                   camera=dict(up=dict(x=0, y=0, z=1),
                               eye=dict(x=1.5, y=-1.5, z=1))),
        legend=dict(x=0, y=1, bgcolor='rgba(0,0,0,0.5)'),
    )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points', required=True, type=Path)
    parser.add_argument('--boxes', required=True, type=Path)
    parser.add_argument('--frame', help='GT frame ID; defaults to the cloud filename stem')
    parser.add_argument('--html', type=Path,
                        help='Export a single interactive browser scene instead of opening Open3D')
    args = parser.parse_args()

    frame = args.frame or args.points.stem
    xyz, colors, boxes = load_scene(args.points, args.boxes, frame)
    print(f'Frame {frame}: {len(xyz):,} colored points, {len(boxes)} GT boxes', flush=True)

    if args.html:
        if importlib.util.find_spec('plotly') is None:
            parser.exit(1, 'HTML export requires Plotly: python -m pip install plotly\n')
        figure = browser_figure(xyz, colors, boxes)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(str(args.html), include_plotlyjs=True, full_html=True,
                          auto_open=False, default_height='100vh', default_width='100%',
                          config=dict(responsive=True, scrollZoom=True, displaylogo=False))
        print(f'Interactive HTML: {args.html.resolve()}', flush=True)
        return

    problems = []
    if importlib.util.find_spec('open3d') is None:
        problems.append('Open3D is not installed in this Python environment. '
                        'Install it with: python -m pip install open3d')
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        problems.append('DISPLAY is unset. Run in a graphical desktop or an '
                        'OpenGL-capable remote desktop/X11 session, or use '
                        '--html scene.html / run_view_dynsuperclevr_browser.sh.')
    if problems:
        parser.exit(1, '\n'.join(problems) + '\n')

    from visual_utils.open3d_vis_utils import draw_scenes

    print('Opening the original Open3D viewer. Close its window to exit.', flush=True)
    draw_scenes(points=xyz, point_colors=colors, gt_boxes=boxes, draw_origin=False)


if __name__ == '__main__':
    main()
