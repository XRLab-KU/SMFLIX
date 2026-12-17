import os
import json
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm

from data.train.base_dataset import BaseDataset, parse_annotation

try:
    _tqdm_file = open('CONOUT$', 'w') if sys.platform == 'win32' else sys.stderr
except OSError:
    _tqdm_file = sys.stderr


# MotionX was annotated with flat_hand_mean=True (zero hand_pose = flat hand).
# Our SMPL-X model uses flat_hand_mean=False, so its forward applies pose += hand_mean.
# Subtract hand_mean at load time so (motionx - hand_mean) + hand_mean recovers the original pose.
HANDS_MEAN_R = np.array([ 0.11167871, -0.04289218,  0.41644183,  0.10881133,  0.06598568,
        0.75622   , -0.09639297,  0.09091566,  0.18845929, -0.11809504,
       -0.05094385,  0.5295845 , -0.14369841, -0.0552417 ,  0.7048571 ,
       -0.01918292,  0.09233685,  0.3379135 , -0.45703298,  0.19628395,
        0.6254575 , -0.21465237,  0.06599829,  0.50689423, -0.36972436,
        0.06034463,  0.07949023, -0.1418697 ,  0.08585263,  0.63552827,
       -0.3033416 ,  0.05788098,  0.6313892 , -0.17612089,  0.13209307,
        0.37335458,  0.8509643 , -0.27692273,  0.09154807, -0.49983943,
       -0.02655647, -0.05288088,  0.5355592 , -0.04596104,  0.27735803], dtype=np.float32)
HANDS_MEAN_L = np.array([ 0.11167871,  0.04289218, -0.41644183,  0.10881133, -0.06598568,
       -0.75622   , -0.09639297, -0.09091566, -0.18845929, -0.11809504,
        0.05094385, -0.5295845 , -0.14369841,  0.0552417 , -0.7048571 ,
       -0.01918292, -0.09233685, -0.3379135 , -0.45703298, -0.19628395,
       -0.6254575 , -0.21465237, -0.06599829, -0.50689423, -0.36972436,
       -0.06034463, -0.07949023, -0.1418697 , -0.08585263, -0.63552827,
       -0.3033416 , -0.05788098, -0.6313892 , -0.17612089, -0.13209307,
       -0.37335458,  0.8509643 ,  0.27692273, -0.09154807, -0.49983943,
        0.02655647,  0.05288088,  0.5355592 ,  0.04596104, -0.27735803], dtype=np.float32)

def _load_and_parse(args):
    """Worker: load one JSON, validate samples, return lightweight dicts."""
    json_path, image_root, category = args
    with open(json_path, 'r') as f:
        data = json.load(f)

    samples = []
    for img_info, ann in zip(data['images'], data['annotations']):
        img_path = os.path.join(image_root, category, img_info['file_name'])
        if not os.path.exists(img_path):
            continue
        if ann.get('ann_valid', True) is False:
            continue
        parsed = parse_annotation(ann)
        sp = parsed['smplx_params']
        sp['left_hand_pose']  = sp['left_hand_pose'].reshape(-1)  - HANDS_MEAN_L
        sp['right_hand_pose'] = sp['right_hand_pose'].reshape(-1) - HANDS_MEAN_R
        samples.append({
            'img_path': img_path,
            'image_name': img_info['file_name'],
            'id': str(ann['id']),
            'annot': parsed,
        })
    return samples


class MotionXDataset(BaseDataset):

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
        self.datalist = self._load_datalist()
        print(f'[MotionX/{split}] {len(self.datalist)} samples loaded. (ratio={ratio})')

    def _load_datalist(self):
        split_file = os.path.join(self.data_root, 'split', f'{self.split}.txt')
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]

        args_list = []
        for name in names:
            category, clip_name = name.split('/', 1)
            json_path = os.path.join(self.data_root, 'annot', category, f'{clip_name}.json')
            if os.path.exists(json_path):
                args_list.append((json_path, self.image_root, category))

        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = {executor.submit(_load_and_parse, args): i for i, args in enumerate(args_list)}
            results = [None] * len(args_list)
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f'[MotionX/{self.split}] Loading JSONs', file=_tqdm_file):
                idx = futures[future]
                results[idx] = future.result()

        datalist = []
        for samples in results:
            datalist.extend(samples)

        return self._apply_ratio(datalist)