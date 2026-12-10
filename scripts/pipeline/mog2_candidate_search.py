"""Automatic MOG2 candidate search for gimbal video.

This stage deliberately does not use a manually supplied ROI, a tracker, an
ROI crop, or YOLO.  It answers one question only: do stable motion candidates
cover the drone in the original video coordinates?
"""
import argparse
import csv
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def center(box):
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def transform_box(box, matrix):
    x, y, w, h = box
    corners = np.array([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(corners, matrix)[0]
    return [float(mapped[:, 0].min()), float(mapped[:, 1].min()),
            float(mapped[:, 0].max()), float(mapped[:, 1].max())]


def clip_source_box(box, width, height):
    x1, y1, x2, y2 = box
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    return [float(x1), float(y1), float(x2), float(y2)]


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Track:
    """A candidate trajectory in camera-compensated reference coordinates."""

    def __init__(self, track_id, box, source_box, frame_id, window):
        self.id = track_id
        self.box = box
        self.last_source_box = source_box
        self.consecutive = 1
        self.missing = 0
        self.confirmed = False
        self.points = deque([(frame_id, *center(box))], maxlen=window)
        self.total_observations = 1
        self.max_consecutive = 1

    def predicted_center(self, frame_id):
        last_frame, x, y = self.points[-1]
        if len(self.points) < 2:
            return x, y
        old_frame, old_x, old_y = self.points[max(0, len(self.points) - 5)]
        scale = (frame_id - last_frame) / max(1, last_frame - old_frame)
        return x + (x - old_x) * scale, y + (y - old_y) * scale

    def update(self, box, source_box, frame_id):
        self.box = box
        self.last_source_box = source_box
        self.consecutive = self.consecutive + 1 if self.missing == 0 else 1
        self.max_consecutive = max(self.max_consecutive, self.consecutive)
        self.missing = 0
        self.total_observations += 1
        self.points.append((frame_id, *center(box)))

    def mark_missing(self):
        self.missing += 1
        self.consecutive = 0

    def motion(self):
        if len(self.points) < 2:
            return 0.0, 0.0
        values = [(x, y) for _, x, y in self.points]
        net = distance(values[0], values[-1])
        path = sum(distance(a, b) for a, b in zip(values, values[1:]))
        return net, net / path if path else 0.0


def estimate_transform(previous, current, previous_to_reference):
    """Estimate current-frame -> reference-frame camera transform."""
    height, width = current.shape
    if previous is None:
        return previous_to_reference, np.full((height, width), 255, np.uint8), True
    feature_mask = np.zeros_like(previous)
    margin_x, margin_y = round(width * 0.08), round(height * 0.05)
    feature_mask[margin_y:height - margin_y, margin_x:width - margin_x] = 255
    points = cv2.goodFeaturesToTrack(previous, 600, 0.01, 8, mask=feature_mask)
    affine = None
    if points is not None and len(points) >= 20:
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=3)
        good = status.ravel() == 1
        if good.sum() >= 20:
            affine, inliers = cv2.estimateAffinePartial2D(
                moved[good], points[good], method=cv2.RANSAC, ransacReprojThreshold=1.0)
            if affine is not None and (inliers is None or inliers.sum() < 20):
                affine = None
    if affine is None:
        return previous_to_reference, np.zeros((height, width), np.uint8), False
    current_to_previous = np.eye(3, dtype=np.float64)
    current_to_previous[:2] = affine
    current_to_reference = previous_to_reference @ current_to_previous
    valid = cv2.warpAffine(np.full((height, width), 255, np.uint8), current_to_reference[:2], (width, height))
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
    return current_to_reference, valid, True


def collect_candidates(mask, args):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not args.min_area <= area <= args.max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 2 or h < 2 or w > args.max_size or h > args.max_size:
            continue
        aspect = w / float(h)
        if args.min_aspect <= aspect <= args.max_aspect:
            boxes.append((x, y, w, h))
    return contours, boxes


def associate(tracks, candidate_boxes, source_boxes, frame_id, args, next_track_id):
    pairs = []
    for track_index, track in enumerate(tracks):
        px, py = track.predicted_center(frame_id)
        _, _, old_w, old_h = track.box
        gate = args.match_distance * (1 + 0.15 * min(track.missing, 3))
        for candidate_index, box in enumerate(candidate_boxes):
            cx, cy = center(box)
            _, _, width, height = box
            size_ratio = max(width / old_w, old_w / width, height / old_h, old_h / height)
            candidate_distance = math.hypot(cx - px, cy - py)
            if size_ratio <= args.max_size_ratio and candidate_distance <= gate:
                cost = candidate_distance / gate + .25 * (abs(math.log(width / old_w)) + abs(math.log(height / old_h)))
                pairs.append((cost, track_index, candidate_index))
    used_tracks, used_candidates = set(), set()
    for _, track_index, candidate_index in sorted(pairs):
        if track_index not in used_tracks and candidate_index not in used_candidates:
            tracks[track_index].update(candidate_boxes[candidate_index], source_boxes[candidate_index], frame_id)
            used_tracks.add(track_index)
            used_candidates.add(candidate_index)
    for index, track in enumerate(tracks):
        if index not in used_tracks:
            track.mark_missing()
    for index, box in enumerate(candidate_boxes):
        if index not in used_candidates:
            tracks.append(Track(next_track_id, box, source_boxes[index], frame_id, args.motion_window))
            next_track_id += 1
    return [track for track in tracks if track.missing <= args.max_missing], next_track_id


def make_output(root, video):
    root = Path(root) / ('test' + Path(video).stem) / 'runs'
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S_mog2_candidates')
    output = root / stamp
    suffix = 1
    while output.exists():
        suffix += 1
        output = root / f'{stamp}_{suffix}'
    for directory in (output, output / 'data', output / 'videos', output / 'code'):
        directory.mkdir(parents=True, exist_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--output-root', default='.')
    parser.add_argument('--seconds', type=float, default=10.0, help='0 processes the entire video')
    parser.add_argument('--process-fps', type=float, default=10.0)
    parser.add_argument('--work-width', type=int, default=1920, help='Use 1920 for small targets; lower only after profiling')
    parser.add_argument('--warmup-seconds', type=float, default=1.0)
    parser.add_argument('--var-threshold', type=float, default=36.0)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--min-area', type=float, default=10.0)
    parser.add_argument('--max-area', type=float, default=1600.0)
    parser.add_argument('--max-size', type=int, default=90)
    parser.add_argument('--min-aspect', type=float, default=.20)
    parser.add_argument('--max-aspect', type=float, default=5.0)
    parser.add_argument('--max-foreground-ratio', type=float, default=.15)
    parser.add_argument('--max-candidates', type=int, default=250)
    parser.add_argument('--match-distance', type=float, default=35.0)
    parser.add_argument('--max-size-ratio', type=float, default=2.5)
    parser.add_argument('--min-continuous-frames', type=int, default=8)
    parser.add_argument('--min-net-motion', type=float, default=4.0)
    parser.add_argument('--min-path-efficiency', type=float, default=.35)
    parser.add_argument('--motion-window', type=int, default=20)
    parser.add_argument('--max-missing', type=int, default=6)
    parser.add_argument('--top-candidates', type=int, default=5)
    args = parser.parse_args()
    if min(args.process_fps, args.work_width, args.min_area, args.max_area, args.min_continuous_frames, args.top_candidates) <= 0:
        parser.error('Positive parameters must be greater than zero')
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    source_width, source_height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or min(source_width, source_height) <= 0:
        raise RuntimeError('Invalid video metadata')
    scale = min(1.0, args.work_width / source_width)
    width, height = round(source_width * scale), round(source_height * scale)
    stride = max(1, round(fps / args.process_fps))
    effective_fps = fps / stride
    warmup = max(1, round(args.warmup_seconds * effective_fps))
    output = make_output(args.output_root, args.video)
    preview = cv2.VideoWriter(str(output / 'videos' / 'candidate_preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), effective_fps, (width, height))
    mask_video = cv2.VideoWriter(str(output / 'videos' / 'candidate_mask.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), effective_fps, (width, height))
    if not preview.isOpened() or not mask_video.isOpened():
        raise RuntimeError('Cannot open candidate diagnostic video')
    candidate_file = (output / 'data' / 'candidate_observations.csv').open('w', newline='', encoding='utf-8-sig')
    frame_file = (output / 'data' / 'frame_summary.csv').open('w', newline='', encoding='utf-8-sig')
    candidate_writer = csv.DictWriter(candidate_file, fieldnames=['frame', 'time', 'track_id', 'status', 'confirmed', 'consecutive', 'net_motion', 'path_efficiency', 'x1_source', 'y1_source', 'x2_source', 'y2_source'])
    frame_writer = csv.DictWriter(frame_file, fieldnames=['frame', 'time', 'state', 'foreground_ratio', 'raw_contours', 'candidate_boxes', 'active_tracks', 'confirmed_tracks', 'alignment_ok'])
    candidate_writer.writeheader()
    frame_writer.writeheader()
    mog = cv2.createBackgroundSubtractorMOG2(history=max(20, warmup * 3), varThreshold=args.var_threshold, detectShadows=False)
    previous = None
    current_to_reference = np.eye(3, dtype=np.float64)
    tracks, archive, next_track_id = [], {}, 1
    frame_id = samples = 0
    start = time.perf_counter()
    try:
        while True:
            ok, source = cap.read()
            if not ok:
                break
            frame_id += 1
            if (frame_id - 1) % stride:
                continue
            timestamp = (frame_id - 1) / fps
            if args.seconds and timestamp >= args.seconds:
                break
            samples += 1
            raw = cv2.cvtColor(cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            current_to_reference, valid, alignment_ok = estimate_transform(previous, raw, current_to_reference)
            previous = raw
            stable = cv2.warpAffine(raw, current_to_reference[:2], (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = mog.apply(cv2.GaussianBlur(stable, (3, 3), 0), learningRate=args.learning_rate)
            mask = cv2.medianBlur(mask, 3)
            # No morphological opening: it frequently erases a 10–30 pixel target.
            mask[valid == 0] = 0
            foreground_ratio = cv2.countNonZero(mask) / float(mask.size)
            contours, boxes = collect_candidates(mask, args)
            valid_sample = samples > warmup and alignment_ok and foreground_ratio <= args.max_foreground_ratio and len(boxes) <= args.max_candidates
            if valid_sample:
                inverse = np.linalg.inv(current_to_reference)
                source_boxes = [clip_source_box(transform_box(box, inverse), width, height) for box in boxes]
                source_boxes = [[x1 * source_width / width, y1 * source_height / height, x2 * source_width / width, y2 * source_height / height] for x1, y1, x2, y2 in source_boxes]
                old_tracks = tracks[:]
                tracks, next_track_id = associate(tracks, boxes, source_boxes, frame_id, args, next_track_id)
                for track in old_tracks:
                    if track not in tracks:
                        archive[track.id] = track
            else:
                for track in tracks:
                    track.mark_missing()
                old_tracks = tracks[:]
                tracks = [track for track in tracks if track.missing <= args.max_missing]
                for track in old_tracks:
                    if track not in tracks:
                        archive[track.id] = track
            confirmed = []
            for track in tracks:
                net, efficiency = track.motion()
                track.confirmed = track.missing == 0 and track.consecutive >= args.min_continuous_frames and net >= args.min_net_motion and efficiency >= args.min_path_efficiency
                if track.confirmed:
                    confirmed.append((track, net, efficiency))
                    x1, y1, x2, y2 = track.last_source_box
                    candidate_writer.writerow({'frame': frame_id, 'time': round(timestamp, 6), 'track_id': track.id, 'status': 'CANDIDATE', 'confirmed': 1, 'consecutive': track.consecutive, 'net_motion': round(net, 3), 'path_efficiency': round(efficiency, 4), 'x1_source': round(x1, 3), 'y1_source': round(y1, 3), 'x2_source': round(x2, 3), 'y2_source': round(y2, 3)})
            state = 'WARMUP' if samples <= warmup else 'DISTURBED' if not valid_sample else 'CANDIDATES' if confirmed else 'SEARCHING'
            frame_writer.writerow({'frame': frame_id, 'time': round(timestamp, 6), 'state': state, 'foreground_ratio': round(foreground_ratio, 6), 'raw_contours': len(contours), 'candidate_boxes': len(boxes), 'active_tracks': len(tracks), 'confirmed_tracks': len(confirmed), 'alignment_ok': int(alignment_ok)})
            display = cv2.cvtColor(stable, cv2.COLOR_GRAY2BGR)
            # Yellow: motion observations; green: confirmed candidates.  This
            # exposes false positives instead of hiding them behind one target.
            for x, y, w, h in boxes:
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 210, 255), 1)
            for track, net, efficiency in confirmed:
                x, y, w, h = map(round, track.box)
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(display, f'C{track.id} n={net:.1f} e={efficiency:.2f}', (x, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 0), 1)
            cv2.putText(display, f'{state} | raw {len(contours)} | boxes {len(boxes)} | confirmed {len(confirmed)}', (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1)
            preview.write(display)
            mask_video.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    finally:
        cap.release()
        preview.release()
        mask_video.release()
        candidate_file.close()
        frame_file.close()
    for track in tracks:
        archive[track.id] = track
    summary_file = (output / 'data' / 'candidate_summary.csv').open('w', newline='', encoding='utf-8-sig')
    summary_writer = csv.DictWriter(summary_file, fieldnames=['track_id', 'total_observations', 'max_consecutive', 'last_net_motion', 'last_path_efficiency', 'last_x1_source', 'last_y1_source', 'last_x2_source', 'last_y2_source'])
    summary_writer.writeheader()
    ranked = []
    for track in archive.values():
        net, efficiency = track.motion()
        x1, y1, x2, y2 = track.last_source_box
        item = {'track_id': track.id, 'total_observations': track.total_observations, 'max_consecutive': track.max_consecutive, 'last_net_motion': round(net, 3), 'last_path_efficiency': round(efficiency, 4), 'last_x1_source': round(x1, 3), 'last_y1_source': round(y1, 3), 'last_x2_source': round(x2, 3), 'last_y2_source': round(y2, 3)}
        ranked.append(item)
    ranked.sort(key=lambda item: (item['max_consecutive'], item['last_path_efficiency'], item['last_net_motion']), reverse=True)
    summary_writer.writerows(ranked)
    summary_file.close()
    report = {'mode': 'automatic_mog2_candidate_search', 'input_video': args.video, 'manual_roi_used': False, 'roi_used': False, 'yolo_used': False, 'source_size': [source_width, source_height], 'source_fps': fps, 'work_size': [width, height], 'effective_process_fps': effective_fps, 'processed_samples': samples, 'elapsed_seconds': time.perf_counter() - start, 'candidate_tracks_total': len(ranked), 'top_candidate_tracks': ranked[:args.top_candidates], 'interpretation': 'Candidates are motion proposals. A green box does not confirm a drone.'}
    (output / 'data' / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'README.txt').write_text('Yellow boxes: all MOG2 motion observations.\nGreen boxes: tracks passing continuity and camera-compensated motion rules.\nAll CSV coordinates ending in _source are original-video pixel coordinates.\nNo ROI, tracker initialization, or YOLO is used.\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('Output:', output)


if __name__ == '__main__':
    main()
