import os
import json
import sys
import glob
import pickle
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from data.train.base_dataset import BaseDataset, parse_annotation, long_path

try:
    _tqdm_file = open('CONOUT$', 'w') if sys.platform == 'win32' else sys.stderr
except OSError:
    _tqdm_file = sys.stderr


def _load_and_parse(args):
    """Worker: load one JSON, validate samples, return lightweight dicts."""
    json_path, image_root = args
    with open(long_path(json_path), 'r') as f:
        data = json.load(f)

    samples = []
    for img_info, ann in zip(data['images'], data['annotations']):
        img_path = os.path.join(image_root, img_info['file_name'])
        if not os.path.exists(long_path(img_path)):
            continue
        if ann.get('ann_valid', True) is False:
            continue
        parsed = parse_annotation(ann)
        samples.append({
            'img_path': img_path,
            'image_name': img_info['file_name'],
            'id': str(ann['id']),
            'annot': parsed,
        })
    return samples


class TalkshowDataset(BaseDataset):

    DATA_AUG_CONFIG = {
        'color_scale': 0.2,
        'do_flip': False,
        'flip_aug_rate': 0.5,
        'extreme_crop_aug_level': 1,
        'extreme_crop_aug_rate': 0.1,
        'rot_aug_rate': 0.6,
        'rot_factor': 30,
        'scale_aug_rate': 0.95,
        'scale_factor': [0.75, 1.2],  # [min, max], uniformly sampled
        'trans_aug_rate': 0.95,
        'trans_factor': [0.25, 0.1],  # [x, y]
    }

    def __init__(self, cfg, split, data_root, ratio=1.0):
        super().__init__(cfg, split, data_root, ratio)
        self.image_root = os.path.join(data_root, 'images')
        self.datalist = self._load_datalist()
        print(f'[Talkshow/{split}] {len(self.datalist)} samples loaded. (ratio={ratio})')

    def _load_datalist(self):
        # cache of the ratio-applied datalist; delete it when annot/images change
        cache_path = os.path.join(self.data_root, 'cache', f'{self.split}_{self.ratio}.pkl')
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                print(f'[Talkshow/{self.split}] Loading cache {cache_path}')
                return pickle.load(f)

        split_file = os.path.join(self.data_root, 'split', f'{self.split}.txt')
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]

        args_list = []
        for name in names:
            # name: "category/video_name" → glob all clip JSONs under that video
            video_dir = os.path.join(self.data_root, 'annot', name)
            json_files = sorted(glob.glob(os.path.join(video_dir, '*.json')))
            for jp in json_files:
                args_list.append((jp, self.image_root))

        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = {executor.submit(_load_and_parse, args): i for i, args in enumerate(args_list)}
            results = [None] * len(args_list)
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f'[Talkshow/{self.split}] Loading JSONs', file=_tqdm_file):
                idx = futures[future]
                results[idx] = future.result()

        datalist = []
        for samples in results:
            datalist.extend(samples)

        datalist = self._apply_ratio(datalist)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(datalist, f)
        print(f'[Talkshow/{self.split}] Saved cache {cache_path}')
        return datalist