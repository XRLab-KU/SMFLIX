"""Extract video frames for one split of a SMFLIX-Set dataset.

Only the videos named in <root>/split/<split>.txt are processed. Frames are numbered
from 1 so that they match the `file_name` entries of the annotation JSONs:

    <root>/<video_dir>/<rel>/<stem>.mp4  ->  <root>/images/<rel>/<stem>/<frame name>

Frames keep the video's native numbering, except for datasets with `fps` set (UBody):
those are resampled to that frame rate, matching the frames the annotations were made on.

Usage:
    python data/extract_frames.py --dataset ubody --root /path/to/SMFLIX-Set/UBody --split test
"""
import argparse
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import cv2
from tqdm import tqdm


def _ubody_scene(rel, stem):
    """'Movie_S1_scene006' -> 'Movie_S1' (split entries are scene ids)."""
    m = re.match(r'(.+_S\d+)', stem)
    return m.group(1) if m else stem


# Per-dataset differences. `folder` is the dataset's folder under SMFLIX-Set;
# `frame` must match the annotation JSON file names;
# `key` maps a video (rel = parent dir relative to video_dir, stem) to its split entry;
# `fps` resamples to that frame rate (None = native frames).
DATASETS = {
    'ubody':      dict(folder='UBody',      video_dir='videos',     frame='{:06d}.png',       key=_ubody_scene, fps=30),
    'motionx':    dict(folder='Motion-X++', video_dir='videos',     frame='frame_{:06d}.jpg', key=lambda rel, stem: f'{rel}/{stem}', fps=None),
    'signavatar': dict(folder='SignAvatar', video_dir='raw_videos', frame='frame_{:06d}.jpg', key=lambda rel, stem: stem, fps=None),
    'talkshow':   dict(folder='Talkshow',   video_dir='videos',     frame='{:06d}.jpg',       key=lambda rel, stem: rel, fps=None),
}


def src_index(k, src_fps, dst_fps):
    """Output frame k (0-based) -> native frame it shows (0-based): nearest, ties rounded up."""
    return int(Fraction(k) * src_fps / dst_fps + Fraction(1, 2))


def extract_video(mp4_file, out_dir, frame_fmt, step, jpg_quality, dst_fps=None):
    """Save every `step`-th output frame (1, 1+step, ...) of one video. Returns 'ok', 'skip' or 'error'.

    Frames are written to <out_dir>.partial and moved to out_dir when the video is done, so a video
    whose out_dir exists is complete and is skipped.

    With `dst_fps`, output frame k shows native frame src_index(k), and the video yields
    floor(N * dst_fps / src_fps + 1/2) frames (N = native frame count).
    """
    if out_dir.exists():
        return 'skip'
    final_dir, out_dir = out_dir, out_dir.with_name(out_dir.name + '.partial')
    shutil.rmtree(out_dir, ignore_errors=True)
    cap = cv2.VideoCapture(str(mp4_file))
    if not cap.isOpened():
        return 'error'
    src_fps = Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(1001) if dst_fps else None
    if dst_fps and src_fps <= 0:
        return 'error'
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpg_quality] if frame_fmt.endswith('.jpg') else []

    def save(k, frame):
        if k % step == 0:
            cv2.imwrite(str(out_dir / frame_fmt.format(k + 1)), frame, params)

    n_src = 0      # native frames read so far
    k = 0          # next output frame
    frame = None
    while True:
        ret, cur = cap.read()
        if not ret:
            break
        frame = cur
        if dst_fps is None:
            save(n_src, frame)
        else:
            while src_index(k, src_fps, dst_fps) == n_src:
                save(k, frame)
                k += 1
        n_src += 1
    cap.release()

    if dst_fps and n_src:
        # Output frames past the last native frame repeat it.
        n_out = int(Fraction(n_src) * dst_fps / src_fps + Fraction(1, 2))
        while k < n_out:
            save(k, frame)
            k += 1
    if n_src == 0:
        shutil.rmtree(out_dir, ignore_errors=True)
        return 'error'
    out_dir.rename(final_dir)
    return 'ok'


def extract_split(dataset, root, split='test', split_file=None, step=1, jpg_quality=95, num_workers=8):
    """Extract the frames of the videos in <root>/split/<split>.txt (or split_file).
    root is the dataset folder, e.g. SMFLIX-Set/UBody. Returns {'ok': n, 'skip': n, 'error': n}."""
    cfg = DATASETS[dataset]
    root = Path(root)
    video_root = root / cfg['video_dir']
    out_root = root / 'images'
    split_file = Path(split_file) if split_file else root / 'split' / f'{split}.txt'

    with open(split_file) as f:
        keys = {line.strip() for line in f if line.strip()}

    videos = []
    found = set()
    for mp4 in sorted(video_root.rglob('*.mp4')):
        rel = mp4.parent.relative_to(video_root).as_posix()
        key = cfg['key'](rel, mp4.stem)
        if key in keys:
            videos.append((mp4, out_root / rel / mp4.stem))
            found.add(key)

    missing = sorted(keys - found)
    print(f'[{dataset}] {split_file}: {len(keys)} entries -> {len(videos)} videos '
          f'({len(missing)} entries without a video)')
    for k in missing[:10]:
        print(f'  missing: {k}')

    results = {'ok': 0, 'skip': 0, 'error': 0}
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futures = {ex.submit(extract_video, mp4, out_dir, cfg['frame'], step, jpg_quality, cfg['fps']): mp4
                   for mp4, out_dir in videos}
        for fut in tqdm(as_completed(futures), total=len(futures), desc='Extracting frames'):
            status = fut.result()
            results[status] += 1
            if status == 'error':
                print(f'  error: {futures[fut]}')
    print(f'Done. ok: {results["ok"]}, skipped (already extracted): {results["skip"]}, error: {results["error"]} -> {out_root}')
    return results


def main():
    parser = argparse.ArgumentParser(description='Extract frames for the videos listed in a split file.')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS))
    parser.add_argument('--root', required=True, help='Dataset root, e.g. SMFLIX-Set/UBody')
    parser.add_argument('--split', default='test', help='Reads <root>/split/<split>.txt')
    parser.add_argument('--split-file', default=None, help='Use this list file instead of --split')
    parser.add_argument('--step', type=int, default=1, help='Keep every STEP-th frame (1 = all frames)')
    parser.add_argument('--jpg-quality', type=int, default=95)
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    extract_split(args.dataset, args.root, args.split, args.split_file, args.step, args.jpg_quality, args.num_workers)


if __name__ == '__main__':
    main()
