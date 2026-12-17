"""
GT data loader for PEAR-fitted SMPL-X+FLAME evaluation datasets.

Subclasses provide split-file location, JSON discovery (split-key -> JSONs),
and image-path resolution. Parses PEAR JSONs and exposes raw SMPLXF params
per sample; GT mesh is built in batches via `build_gt_mesh_batch` (called
from the main loop on the chosen device).
"""
import os.path as osp
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm

from smflix import SMFLIX


# ---------------------------------------------------------------------------
# JSON parsing worker
# ---------------------------------------------------------------------------
def _load_and_parse(args):
    """Parse one PEAR JSON, return list of per-image data dicts.
    args = (json_path, image_root, image_prefix, resolve_fn)."""
    json_path, image_root, image_prefix, resolve_fn = args
    with open(json_path, 'r') as f:
        d = json.load(f)

    samples = []
    for img_info, ann in zip(d['images'], d['annotations']):
        if ann.get('ann_valid', True) is False:
            continue
        img_path = resolve_fn(image_root, image_prefix, img_info['file_name'])
        if not osp.exists(img_path):
            continue
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception:
            continue

        sp = ann['smplx_params']
        fp = ann['flame_params']
        cp = ann['camera_params']

        smplxf_params = {
            'betas':           np.asarray(sp['smplx_shape'],         dtype=np.float32),
            'betas_head':      np.asarray(fp['flame_shape'],         dtype=np.float32),
            'global_orient':   np.asarray(sp['global_pose'],         dtype=np.float32).reshape(3),
            'body_pose':       np.asarray(sp['body_pose'],           dtype=np.float32).reshape(-1),
            'left_hand_pose':  np.asarray(sp['left_hand_pose'],      dtype=np.float32).reshape(-1),
            'right_hand_pose': np.asarray(sp['right_hand_pose'],     dtype=np.float32).reshape(-1),
            'jaw_pose':        np.asarray(fp['jaw_params'],          dtype=np.float32).reshape(3),
            'expression':      np.asarray(fp['expression_params'],   dtype=np.float32).reshape(-1),
            'eyelid':          np.asarray(fp['eyelid_params'],       dtype=np.float32).reshape(2),
            'transl':          np.asarray(sp['camera_RT_params'],    dtype=np.float32)[:3, 3],
        }
        cam_param = {
            'focal':   np.asarray(cp['focal'],   dtype=np.float32),
            'princpt': np.asarray(cp['princpt'], dtype=np.float32),
        }
        # PEAR square bbox (center, scale) — pred render cam for ehm/smplxf.
        bbox = {
            'center': np.asarray(ann['center'], dtype=np.float32),
            'scale':  np.asarray(ann['scale'],  dtype=np.float32),
        }

        # GT 2D face keypoints (68, 3) = (x, y, conf); used for the composite debug render.
        fk = ann.get('keypoints_2d', {}).get('face_kpts')
        face_kpts = np.asarray(fk, dtype=np.float32) if fk is not None else None
        # GT face-validity flag (count_face_valid.py -> ann['face_valid']); gates LE.
        face_valid = int(ann.get('face_valid', 0))

        samples.append({
            'img_path':      img_path,
            'image_name':    img_info['file_name'],
            'ann_id':        int(ann['id']),
            'img_shape':     (img_h, img_w),
            'smplxf_params': smplxf_params,
            'cam_param':     cam_param,
            'bbox':          bbox,
            'face_kpts':     face_kpts,
            'face_valid':    face_valid,
        })
    return samples


# ---------------------------------------------------------------------------
# Base Dataset
# ---------------------------------------------------------------------------
class SMPLFX_BASE(Dataset):
    """PEAR-fitted GT loader. Each item:
        {image_name, ann_id, img_path, img_shape, cam_param, smplxf_params}.
    GT mesh is built in batches via `build_gt_mesh_batch`.

    Subclass contract:
      DEFAULT_DIRNAME : str   — informational; data_root is supplied by caller
      PRETTY_NAME     : str   — header line for evaluator output
      SPLITS_SUBDIR   : str   — subdir of split files ('' for data_root)
      _build_json_map(self) -> dict[split_key, list[(json_path, image_prefix)]]
      _resolve_image_path(self, image_root, image_prefix, file_name) -> str
            (defaults to osp.join; override only when `file_name` is already
             a full relative path under image_root)
    """

    DEFAULT_DIRNAME       = ''
    PRETTY_NAME           = ''
    SPLITS_SUBDIR         = 'split'
    FLAT_HAND_MEAN        = False
    NUM_BETAS             = 10
    NUM_BETAS_HEAD        = 300
    NUM_EXPRESSION_COEFFS = 50

    def __init__(self, data_root, human_model_path, data_split='test',
                 ratio=1.0, device='cpu'):
        self.data_split       = data_split
        self.ratio            = ratio
        self.data_root        = data_root
        self.human_model_path = human_model_path
        self.image_root       = osp.join(self.data_root, 'images')
        self.device           = device

        self.json_map = self._build_json_map()
        self.datalist = self._load_datalist()
        print(f'[{type(self).__name__}/{data_split}] {len(self.datalist)} samples loaded. '
              f'(ratio={ratio})')

        # SMFLIX layer for GT mesh (device-resident; called by build_gt_mesh_batch)
        self.smplxf_layer = SMFLIX(
            model_path=osp.join(self.human_model_path, 'SMFLIX'),
            gender='neutral',
            use_pca=False,
            flat_hand_mean=self.FLAT_HAND_MEAN,
            num_betas=self.NUM_BETAS,
            num_betas_head=self.NUM_BETAS_HEAD,
            num_expression_coeffs=self.NUM_EXPRESSION_COEFFS,
            create_eyelid=True,
            add_teeth=False,
            use_face_contour=False,
            ext='npz',
        ).to(device).eval()

    def _split_file_path(self, data_split):
        if self.SPLITS_SUBDIR:
            return osp.join(self.data_root, self.SPLITS_SUBDIR, f'{data_split}.txt')
        return osp.join(self.data_root, f'{data_split}.txt')

    def _build_json_map(self):
        raise NotImplementedError

    def _resolve_image_path(self, image_root, image_prefix, file_name):
        return osp.join(image_root, image_prefix, file_name)

    def _load_datalist(self):
        split_file = self._split_file_path(self.data_split)
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]
        missing = [n for n in names if n not in self.json_map]
        print(f'[{type(self).__name__}/{self.data_split}] {len(names)} split entries, '
              f'{len(missing)} without annot: {missing[:10]}{" ..." if len(missing) > 10 else ""}')

        args_list = []
        for name in names:
            for json_path, image_prefix in self.json_map.get(name, []):
                args_list.append((json_path, self.image_root, image_prefix,
                                  self._resolve_image_path))

        with ProcessPoolExecutor(max_workers=8) as ex:
            futures = {ex.submit(_load_and_parse, a): i for i, a in enumerate(args_list)}
            results = [None] * len(args_list)
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc=f'[{type(self).__name__}/{self.data_split}] Loading JSONs'):
                results[futures[fut]] = fut.result()

        datalist = []
        for samples in results:
            datalist.extend(samples)

        if self.ratio < 1.0 and len(datalist) > 0:
            n = max(1, int(len(datalist) * self.ratio))
            indices = np.linspace(0, len(datalist) - 1, n).astype(int)
            datalist = [datalist[i] for i in indices]
        return datalist

    # ----- GT mesh (batched) -----
    def build_gt_mesh_batch(self, batch_params):
        """SMPLXF forward in cam-space, batched on `self.device`.

        Args:
            batch_params: dict[str, torch.Tensor] with batched SMPLXF params:
                betas (B, NUM_BETAS), betas_head (B, ...),
                global_orient (B, 3), body_pose (B, ...),
                left_hand_pose (B, ...), right_hand_pose (B, ...),
                jaw_pose (B, 3), expression (B, ...), eyelid (B, 2),
                transl (B, 3).  Tensors will be moved to `self.device`.

        Returns:
            (B, V, 3) torch.Tensor on `self.device`.
        """
        bp = {k: v.to(self.device, non_blocking=True) for k, v in batch_params.items()}
        B  = bp['global_orient'].shape[0]
        with torch.no_grad():
            out = self.smplxf_layer(
                betas           = bp['betas'],
                betas_head      = bp['betas_head'],
                global_orient   = bp['global_orient'],
                body_pose       = bp['body_pose'],
                left_hand_pose  = bp['left_hand_pose'],
                right_hand_pose = bp['right_hand_pose'],
                jaw_pose        = bp['jaw_pose'],
                leye_pose       = torch.zeros(B, 3).to(self.device),
                reye_pose       = torch.zeros(B, 3).to(self.device),
                expression      = bp['expression'],
                eyelid          = bp['eyelid'],
                transl          = bp['transl'],
                return_verts=True,
            )
        return out.vertices

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        data = self.datalist[idx]
        return {
            'image_name':    data['image_name'],
            'ann_id':        data['ann_id'],
            'img_path':      data['img_path'],
            'img_shape':     data['img_shape'],
            'cam_param':     data['cam_param'],
            'bbox':          data['bbox'],
            'smplxf_params': data['smplxf_params'],
            'face_kpts':     data['face_kpts'],
            'face_valid':    data['face_valid'],
        }