import os
import re
import json
import sys
import glob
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
    json_path, image_root, image_prefix = args
    with open(json_path, 'r') as f:
        data = json.load(f)

    samples = []
    for img_info, ann in zip(data['images'], data['annotations']):
        img_path = os.path.join(image_root, image_prefix, img_info['file_name'])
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


class UBodyDataset(BaseDataset):

    # Augmentation config for this dataset (keys: see dataset_utils.DEFAULT_DATA_AUG_CONFIG)
    DATA_AUG_CONFIG = {
        'color_scale': 0.2,
        'do_flip': False,
        'flip_aug_rate': 0.5,
        'extreme_crop_aug_level': 1,
        'extreme_crop_aug_rate': 0.1,
        'rot_aug_rate': 0.6,
        'rot_factor': 30,
        'scale_aug_rate': 0.95,
        'scale_factor': [0.8, 1.15],  # [min, max], uniformly sampled
        'trans_aug_rate': 0.95,
        'trans_factor': [0.25, 0.1],  # [x, y]
    }

    def __init__(self, cfg, split, data_root, ratio=1.0):
        super().__init__(cfg, split, data_root, ratio)
        self.image_root = os.path.join(data_root, 'images')
        self.json_map = self._build_json_map()
        self.datalist = self._load_datalist()
        print(f'[UBody/{split}] {len(self.datalist)} samples loaded. (ratio={ratio})')

    def _build_json_map(self):
        """Build mapping: parent_name → [(json_path, image_prefix), ...]

        Example:
            "Interview_S1" → [
                ("D:/.../Interview_S1_Trim1.json", "Interview/Interview_S1_Trim1"),
                ("D:/.../Interview_S1_Trim2.json", "Interview/Interview_S1_Trim2"),
            ]
        """
        pear_optim_dir = os.path.join(self.data_root, 'annot')
        json_files = glob.glob(os.path.join(pear_optim_dir, '**', '*.json'), recursive=True)

        json_map = {}
        for jp in json_files:
            scene_name = os.path.splitext(os.path.basename(jp))[0]

            # parent_name: "Interview_S1_Trim1" → "Interview_S1"
            m = re.match(r'(.+_S\d+)', scene_name)
            parent_name = m.group(1) if m else scene_name

            # image_prefix: path between annot/ and filename
            rel = os.path.relpath(os.path.dirname(jp), pear_optim_dir)
            image_prefix = rel.replace('\\', '/')

            if parent_name not in json_map:
                json_map[parent_name] = []
            json_map[parent_name].append((jp, image_prefix))

        return json_map

    def _load_datalist(self):
        split_file = os.path.join(self.data_root, 'split', f'{self.split}.txt')
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]

        args_list = []
        for name in names:
            if name not in self.json_map:
                continue
            for json_path, image_prefix in self.json_map[name]:
                args_list.append((json_path, self.image_root, image_prefix))

        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = {executor.submit(_load_and_parse, args): i for i, args in enumerate(args_list)}
            results = [None] * len(args_list)
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f'[UBody/{self.split}] Loading JSONs', file=_tqdm_file):
                idx = futures[future]
                results[idx] = future.result()

        datalist = []
        for samples in results:
            datalist.extend(samples)

        return self._apply_ratio(datalist)