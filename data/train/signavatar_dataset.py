import os
import json
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from data.train.base_dataset import BaseDataset, parse_annotation

try:
    _tqdm_file = open('CONOUT$', 'w') if sys.platform == 'win32' else sys.stderr
except OSError:
    _tqdm_file = sys.stderr


def _load_and_parse(args):
    """Worker: load one JSON, validate samples, return lightweight dicts."""
    json_path, image_root = args
    with open(json_path, 'r') as f:
        data = json.load(f)

    samples = []
    for img_info, ann in zip(data['images'], data['annotations']):
        img_path = os.path.join(image_root, img_info['file_name'])
        if not os.path.exists(img_path):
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


class SignAvatarDataset(BaseDataset):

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
        print(f'[SignAvatar/{split}] {len(self.datalist)} samples loaded. (ratio={ratio})')

    def _load_datalist(self):
        split_file = os.path.join(self.data_root, 'split', f'{self.split}.txt')
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]

        args_list = [
            (os.path.join(self.data_root, 'annot', f'{name}.json'), self.image_root)
            for name in names
        ]

        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = {executor.submit(_load_and_parse, args): i for i, args in enumerate(args_list)}
            results = [None] * len(args_list)
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f'[SignAvatar/{self.split}] Loading JSONs', file=_tqdm_file):
                idx = futures[future]
                results[idx] = future.result()

        datalist = []
        for samples in results:
            datalist.extend(samples)

        return self._apply_ratio(datalist)