"""Download the Talkshow source videos from YouTube and cut them into the SMFLIX clips.

Same steps as SHOW's download_youtube.py and speech2gesture's crop_intervals.py:
  1. yt-dlp the video; if it is not 29.97 fps, convert it with `ffmpeg -r 30000/1001`.
  2. cut each interval of talkshow_intervals.csv with `ffmpeg -i <video> -ss <start> -to <end>`.
talkshow_intervals.csv is SHOW_intervals_subject4.csv reduced to the annotated intervals, plus a `shift`
column: how many frames (may be fractional) the clip start/end are moved earlier so that the frames
match the annotations. The audio moves with them, so it starts up to one frame early.
Other differences: the video is taken at 1280x720 (the resolution of the annotations), and clip
names use '_' instead of ':'.

    <root>/raw_videos/<host>/<video>                                        # source videos
    <root>/videos/<host>/<video>/<host>_<video>_<HH_MM_SS>-<HH_MM_SS>.mp4   # clips

Videos that fail to download (YouTube often answers HTTP 403) are tried again up to `--retries` times after
the others, and those still failing are listed at the end. `--workers` videos are prepared at once.
Files are written under a temporary name first, so an interrupted run can simply be started again.

Usage:
    python data/talkshow/prepare_videos.py --root /path/to/SMFLIX-Set/Talkshow [--speaker oliver] [--workers 4] [--retries 3]
"""
import argparse
import csv
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
FRAME = 1001 / 30000
SPEAKERS = ['chemistry', 'conan', 'oliver', 'seth']
YTDLP_FORMAT = 'bv*[height=720][ext=mp4]+ba[ext=m4a]/b[height=720][ext=mp4]'


def load_intervals(csv_path, speaker=None):
    """{(host, video): [(start, end, shift), ...]} with times as 'H:MM:SS' and shift in frames."""
    intervals = defaultdict(list)
    with open(csv_path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if speaker is None or r['speaker'] == speaker:
                intervals[(r['speaker'], r['video_fn'])].append((r['start_time'], r['end_time'], float(r['shift'])))
    return intervals


def load_links(csv_path):
    with open(csv_path, encoding='utf-8') as f:
        return {r['video_fn']: r['video_link'] for r in csv.DictReader(f)}


def seconds(t):
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + int(s)


def clip_name(host, video, start, end):
    hms = lambda t: '_'.join(f'{int(x):02d}' for x in t.split(':'))
    return f'{host}_{video}_{hms(start)}-{hms(end)}.mp4'


def download(link, dst):
    """Download one video to dst (29.97 fps). Returns True on success."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f'.tmp_{dst.stem}.mp4'
    tmp.unlink(missing_ok=True)
    subprocess.call([sys.executable, '-m', 'yt_dlp', '-q', '--no-warnings', '-f', YTDLP_FORMAT,
                     '--merge-output-format', 'mp4', '-o', str(tmp), link])
    if not tmp.exists():
        return False
    cap = cv2.VideoCapture(str(tmp))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if np.isclose(fps, 29.97, atol=0.03):
        shutil.move(tmp, dst)
    else:
        conv = dst.parent / f'.conv_{dst.stem}.mp4'
        subprocess.call(['ffmpeg', '-v', 'error', '-i', str(tmp), '-r', '30000/1001', '-strict', '-2', str(conv), '-y'])
        tmp.unlink()
        if conv.exists():
            conv.replace(dst)
    return dst.exists()


def cut(src, start, end, shift, dst):
    """Cut [start, end] ('H:MM:SS') of src, moved `shift` frames earlier, to dst."""
    s = max(0.0, seconds(start) - shift * FRAME)
    e = seconds(end) - shift * FRAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f'.tmp_{dst.name}'
    subprocess.call(['ffmpeg', '-v', 'error', '-i', str(src), '-ss', f'{s:.6f}', '-to', f'{e:.6f}',
                     '-strict', '-2', str(tmp), '-y'])
    if tmp.exists():
        tmp.replace(dst)
    return dst.exists()


def prepare(root, link, host, video, clips):
    """Download one video (if needed) and cut its clips. Returns False if the download failed."""
    src = root / 'raw_videos' / host / video
    if not src.exists() and not download(link, src):
        return False
    for start, end, shift in clips:
        dst = root / 'videos' / host / video / clip_name(host, video, start, end)
        if not dst.exists():
            cut(src, start, end, shift, dst)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='Talkshow root, e.g. SMFLIX-Set/Talkshow')
    parser.add_argument('--speaker', default=None, choices=SPEAKERS)
    parser.add_argument('--intervals', default=HERE / 'talkshow_intervals.csv')
    parser.add_argument('--links', default=HERE / 'videos_links.csv')
    parser.add_argument('--workers', type=int, default=4,
                        help='Videos downloaded and cut at the same time (more makes YouTube block the downloads)')
    parser.add_argument('--retries', type=int, default=3, help='Rounds of retrying the failed downloads')
    args = parser.parse_args()

    root = Path(args.root)
    intervals = load_intervals(args.intervals, args.speaker)
    links = load_links(args.links)
    todo = sorted(intervals.items())
    for attempt in range(args.retries + 1):
        if attempt:
            print(f'Retrying {len(todo)} failed downloads (round {attempt}/{args.retries})', flush=True)
        failed = []
        with ThreadPoolExecutor(args.workers) as ex:
            futures = {ex.submit(prepare, root, links.get(video, 'none'), host, video, clips): (host, video)
                       for (host, video), clips in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                ok = fut.result()
                if not ok:
                    failed.append(futures[fut])
                print(f'[{i}/{len(futures)}] {"/".join(futures[fut])}{"" if ok else "  (download failed)"}', flush=True)
        todo = [(key, intervals[key]) for key in sorted(failed)]
        if not todo:
            break

    print(f'Done. {len(todo)} videos failed to download:')
    print('\n'.join(f'{host}/{video}' for (host, video), _ in todo))


if __name__ == '__main__':
    main()
