import os

from torch.utils.data import ConcatDataset

from data.train.signavatar_dataset import SignAvatarDataset
from data.train.ubody_dataset import UBodyDataset
from data.train.motionx_dataset import MotionXDataset
from data.train.talkshow_dataset import TalkshowDataset


def build_dataset(cfg, split='train'):
    type_map = {
        'signavatar': SignAvatarDataset,
        'ubody': UBodyDataset,
        'motionx': MotionXDataset,
        'talkshow': TalkshowDataset,
    }
    # dataset folders under cfg.DATASET.root (SMFLIX-Set)
    folder_map = {
        'signavatar': 'SignAvatar',
        'ubody': 'UBody',
        'motionx': 'Motion-X++',
        'talkshow': 'Talkshow',
    }

    datasets = []
    for src in cfg.DATASET.sources:
        cls = type_map[src.type]
        ratio = src.get('ratio', 1.0) if hasattr(src, 'get') else getattr(src, 'ratio', 1.0)
        ds = cls(cfg, split, os.path.join(cfg.DATASET.root, folder_map[src.type]), ratio)
        datasets.append(ds)

    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)