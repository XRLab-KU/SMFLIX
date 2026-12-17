"""Prepare SMFLIX-Set with one command.

Put the downloaded files into SMFLIX-Set/<dataset>/ (see data/README.md), then run
    python data/prepare.py --root /path/to/SMFLIX-Set [--split test|train|valid|all] [--dataset talkshow ...]

For each dataset folder that exists under --root:
  1. Unzip the downloaded files: annot.zip -> annot/, and the videos (see unpack()).
  2. Talkshow: download the YouTube videos and cut the clips (data/talkshow/prepare_videos.py).
  3. Extract the frames of the videos in split/<split>.txt (data/extract_frames.py):
     every frame for test, every 8th frame (1, 9, 17, ...) for train and valid.
Datasets whose folder is missing are skipped. Finished steps are skipped, so it can be run again.
"""
import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from extract_frames import DATASETS, extract_split  # noqa: E402

SPLITS = ['train', 'valid', 'test']
# Keep every STEP-th frame (1, 1+STEP, ...): all frames for test, every 8th for train/valid
SPLIT_STEP = {'train': 8, 'valid': 8, 'test': 1}
# Motion-X++ categories used by the splits: zip folder name -> videos/<name>
MOTIONX = {c: c for c in ['animation', 'haa500', 'humman', 'kungfu', 'music', 'perform']} | {'idea400_light': 'idea400'}


def unzip(zf, src, dst):
    """Extract the members of zip `zf` under folder `src` ('' = all) into `dst`.
    Skipped if dst exists; written to <dst>.partial first so an interrupted run starts over.
    Characters not allowed in Windows file names are replaced with "_", as in the split files."""
    if dst.exists():
        return False
    print(f'  unzip {Path(zf.filename).name}:{src or "/"} -> {dst}', flush=True)
    tmp = dst.with_name(dst.name + '.partial')
    shutil.rmtree(tmp, ignore_errors=True)
    prefix = f'{src}/' if src else ''
    for info in zf.infolist():
        if info.is_dir() or not info.filename.startswith(prefix):
            continue
        out = tmp / re.sub(r'[<>:"|?*]', '_', info.filename[len(prefix):])  # names valid on Windows ('?' -> '_')
        out.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as s, open(out, 'wb') as d:
            shutil.copyfileobj(s, d, 1 << 20)
    tmp.rename(dst)
    return True


def unpack_motionx(folder):
    """Every zip in the folder: category folders (animation/, ..., idea400_light/) go to videos/<category>;
    zips of category zips (the Google Drive bundles hold video/<category>.zip) are opened one level down."""
    videos = folder / 'videos'
    videos.mkdir(exist_ok=True)
    for z in sorted(p for p in folder.rglob('*.zip') if p.name != 'annot.zip' and 'images' not in p.parts):
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            tops = {n.split('/')[0] for n in names}
            for src, dst in MOTIONX.items():
                if src in tops:
                    unzip(zf, src, videos / dst)
            for n in names:
                m = re.search(r'(?:^|/)([^/]+)\.zip$', n)
                if m and m.group(1) in MOTIONX and not (videos / MOTIONX[m.group(1)]).exists():
                    inner = folder / f'.{m.group(1)}.zip.tmp'
                    with zf.open(n) as s, open(inner, 'wb') as d:
                        shutil.copyfileobj(s, d, 1 << 20)
                    with zipfile.ZipFile(inner) as izf:
                        unzip(izf, m.group(1), videos / MOTIONX[m.group(1)])
                    inner.unlink()


def unpack(name, folder):
    """Unzip the files downloaded into the dataset folder (skipped if already unzipped)."""
    if (folder / 'annot.zip').exists():
        with zipfile.ZipFile(folder / 'annot.zip') as zf:
            tops = {n.split('/')[0] for n in zf.namelist()}
            unzip(zf, 'annot' if tops == {'annot'} else '', folder / 'annot')
    videos_zip = {'ubody': ('videos.zip', 'videos'), 'signavatar': ('train_rgb_front_clips.zip', 'raw_videos')}
    if name in videos_zip:
        zname, sub = videos_zip[name]
        if (folder / zname).exists():
            with zipfile.ZipFile(folder / zname) as zf:
                unzip(zf, sub, folder / sub)
    elif name == 'motionx':
        unpack_motionx(folder)


def main():
    parser = argparse.ArgumentParser(description='Prepare SMFLIX-Set: get the videos and extract the frames.')
    parser.add_argument('--root', required=True, help='SMFLIX-Set folder')
    parser.add_argument('--split', default='test', choices=SPLITS + ['all'], help='Split to extract frames for')
    parser.add_argument('--dataset', nargs='+', default=list(DATASETS), choices=list(DATASETS),
                        help='Datasets to prepare (default: all)')
    parser.add_argument('--num-workers', type=int, default=8, help='Threads for frame extraction')
    args = parser.parse_args()

    root = Path(args.root)
    splits = SPLITS if args.split == 'all' else [args.split]
    summary = []
    for name in args.dataset:
        folder = root / DATASETS[name]['folder']
        if not folder.is_dir():
            summary.append(f'{name}: skipped ({folder} not found)')
            continue
        print(f'===== {name} ({folder})', flush=True)
        unpack(name, folder)

        if name == 'talkshow':
            subprocess.run([sys.executable, str(HERE / 'talkshow' / 'prepare_videos.py'), '--root', str(folder)])

        for split in splits:
            if not (folder / 'split' / f'{split}.txt').exists():
                summary.append(f'{name}/{split}: skipped (split/{split}.txt not found)')
                continue
            res = extract_split(name, folder, split, step=SPLIT_STEP[split], num_workers=args.num_workers)
            summary.append(f'{name}/{split} (step {SPLIT_STEP[split]}): {res["ok"]} videos extracted, {res["skip"]} already done, {res["error"]} errors')

    print('\n===== Summary')
    print('\n'.join(summary))


if __name__ == '__main__':
    main()
