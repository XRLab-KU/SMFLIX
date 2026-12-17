import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision
import cv2

from data.train.dataset_utils import get_example
from utils.graphics_utils import get_full_proj_matrix

def long_path(path):
    """Add \\\\?\\ prefix on Windows to support paths beyond MAX_PATH (260)."""
    if sys.platform == 'win32' and not path.startswith('\\\\?\\'):
        return '\\\\?\\' + os.path.abspath(path)
    return path

DEFAULT_MEAN = 255. * np.array([0., 0., 0.])
DEFAULT_STD = 255. * np.array([1., 1., 1.])
DEFAULT_IMG_SIZE = 256

body_permutation = [0, 1, 5, 6, 7, 2, 3, 4, 8, 12, 13, 14, 9, 10, 11, 16, 15, 18, 17, 22, 23, 24, 19, 20, 21]
extra_permutation = [5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 12, 13, 14, 15, 16, 17, 18]
FLIP_KEYPOINT_PERMUTATION = body_permutation + [25 + i for i in extra_permutation]

# Wholebody (134) flip permutation — separate from the 44-pt SMPL FLIP_KEYPOINT_PERMUTATION.
# Layout matches coco_to_dwpose: body+foot[0:24], face[24:92], left hand[92:113], right hand[113:134].
body_permutation_wb = [0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14, 17, 16, 21, 22, 23, 18, 19, 20]  # 24
_face_flip_local = [
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,   # jaw 0-16
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17,                      # eyebrows 17-26 (R<->L)
    27, 28, 29, 30,                                              # nose bridge (midline)
    35, 34, 33, 32, 31,                                          # nose bottom 31-35
    45, 44, 43, 42, 47, 46,                                      # right eye 36-41 -> left
    39, 38, 37, 36, 41, 40,                                      # left eye 42-47 -> right
    54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55,             # outer mouth 48-59
    64, 63, 62, 61, 60, 67, 66, 65,                             # inner mouth 60-67
]
face_permutation_wb = [24 + i for i in _face_flip_local]              # 68, global 24-91
hand_permutation_wb = list(range(113, 134)) + list(range(92, 113))   # 42, swap L/R hands
FLIP_KEYPOINT_PERMUTATION_WB = body_permutation_wb + face_permutation_wb + hand_permutation_wb  # 134

COCO_TO_DWPOSE_BODY = [0, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]


def coco_to_dwpose(body_kpts, foot_kpts, face_kpts, lefthand_kpts, righthand_kpts):
    """Convert COCO wholebody (133) to DWPose (134) order. Neck is filled with zeros."""
    dwpose_body = np.zeros((18, 3), dtype=np.float32)
    dwpose_body[0] = body_kpts[COCO_TO_DWPOSE_BODY[0]]
    dwpose_body[2:] = body_kpts[COCO_TO_DWPOSE_BODY[1:]]
    return np.concatenate([dwpose_body, foot_kpts, face_kpts, lefthand_kpts, righthand_kpts], axis=0)


def parse_annotation(annot):
    """Convert a raw JSON annotation dict to a lightweight numpy-based dict."""
    result = {}
    result['scale'] = np.array(annot['scale'], dtype=np.float32)
    result['center'] = np.array(annot['center'], dtype=np.float32)

    sp = annot['smplx_params']
    result['smplx_params'] = {
        'global_pose':  np.array(sp['global_pose'], dtype=np.float32),
        'body_pose': np.array(sp['body_pose'], dtype=np.float32),
        'left_hand_pose': np.array(sp['left_hand_pose'], dtype=np.float32),
        'right_hand_pose': np.array(sp['right_hand_pose'], dtype=np.float32),
        'expr': np.pad(np.array(sp['expr'], dtype=np.float32), (0, 50 - len(sp['expr']))),
        'camera_RT_params': np.array(sp['camera_RT_params'], dtype=np.float32),
    }

    fp = annot['flame_params']
    result['flame_params'] = {
        'jaw_params': np.array(fp['jaw_params'], dtype=np.float32),
        'eyelid_params': np.array(fp['eyelid_params'], dtype=np.float32),
        'expression_params': np.array(fp['expression_params'], dtype=np.float32),
        'pose_params': np.array(fp['pose_params'], dtype=np.float32),
    }

    result['id_params'] = {
        'smplx_shape': np.array(sp['smplx_shape'], dtype=np.float32),
        'flame_shape': np.array(fp['flame_shape'], dtype=np.float32),
        'joints_offset': np.zeros((1, 55, 3), dtype=np.float32),
    }

    result['smpl_keypoints_2d'] = np.array(annot['smpl_keypoints_2d'], dtype=np.float32)
    result['smpl_keypoints_3d'] = np.array(annot['smpl_keypoints_3d'], dtype=np.float32)
    kp2d = annot['keypoints_2d']
    result['wholebody_keypoints_2d'] = coco_to_dwpose(
        np.array(kp2d['body_kpts'], dtype=np.float32),
        np.array(kp2d['foot_kpts'], dtype=np.float32),
        np.array(kp2d['face_kpts'], dtype=np.float32),
        np.array(kp2d['lefthand_kpts'], dtype=np.float32),
        np.array(kp2d['righthand_kpts'], dtype=np.float32),
    )

    cp = annot['camera_params']
    result['camera_params'] = {
        'focal': np.array(cp['focal'], dtype=np.float32),
        'princpt': np.array(cp['princpt'], dtype=np.float32),
    }

    result['hand_valid'] = annot['hand_valid']
    result['pose_valid'] = annot['pose_valid']
    return result


class BaseDataset(Dataset):
    """Base dataset with shared __getitem__ and build_tracking_info logic.

    Subclasses must populate self.datalist in __init__.
    Each element: {'img_path': str (absolute), 'annot': dict}
    """

    # Per-dataset augmentation config. Subclasses override this with their own
    # dict (see dataset_utils.DEFAULT_DATA_AUG_CONFIG for keys and defaults).
    # None = use DEFAULT_DATA_AUG_CONFIG.
    DATA_AUG_CONFIG = None

    def __init__(self, cfg, split, data_root, ratio=1.0):
        self.cfg = cfg
        self.split = split
        self.data_root = data_root
        self.ratio = ratio
        self.photo_image_size = cfg.PHOTOMETRIC.photo_image_size
        self.datalist = []

    def _load_datalist(self):
        raise NotImplementedError

    def _apply_ratio(self, datalist):
        if self.ratio < 1.0:
            total = len(datalist)
            n = max(1, int(total * self.ratio))
            indices = np.linspace(0, total - 1, n).astype(int)
            datalist = [datalist[i] for i in indices]
        return datalist

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        data = self.datalist[idx]
        annot = data['annot']

        tracking_info = self.build_tracking_info(annot)

        img_path = data['img_path']
        image = np.array(Image.open(long_path(img_path)).convert('RGB'))

        tracking_info['img_h'] = image.shape[0]
        tracking_info['img_w'] = image.shape[1]

        mask = np.ones((image.shape[0], image.shape[1]), dtype=np.uint8)
        tracking_info['render_valid'] = 0.0

        img_rgba = np.concatenate([image, mask[:, :, None]], axis=2).astype(np.uint8)

        bbox_size = annot['scale'].max()
        center_x = annot['center'][0]
        center_y = annot['center'][1]

        smpl_params = {
            'global_orient': tracking_info['smplx_coeffs']['global_pose'].numpy(),
            'body_pose': tracking_info['smplx_coeffs']['body_pose'].reshape(-1).numpy(),
            'left_hand_pose': tracking_info['smplx_coeffs']['left_hand_pose'].reshape(-1).numpy(),
            'right_hand_pose': tracking_info['smplx_coeffs']['right_hand_pose'].reshape(-1).numpy(),
            'betas': tracking_info['smplx_coeffs']['shape'].numpy(),
            'has_flame': tracking_info['flame_coeffs']['has_flame'],
        }

        kp2d = annot['smpl_keypoints_2d'].copy()
        kp3d = annot['smpl_keypoints_3d'].copy()

        img_patch_rgba, keypoints_2d, keypoints_3d, smpl_params, img_size, trans, keypoints_2d_wb = get_example(
            img_rgba,
            center_x, center_y,
            bbox_size, bbox_size,
            kp2d, kp3d,
            smpl_params,
            FLIP_KEYPOINT_PERMUTATION,
            256, 256,
            DEFAULT_MEAN, DEFAULT_STD,
            do_augment=(self.split == 'train'),
            is_bgr=False, return_trans=True,
            use_skimage_antialias=False,
            border_mode=0,
            keypoints_2d_wb=annot['wholebody_keypoints_2d'].copy(),
            flip_kp_permutation_wb=FLIP_KEYPOINT_PERMUTATION_WB,
            data_aug_config=self.DATA_AUG_CONFIG,
        )

        tracking_info['smplx_coeffs']['global_pose'] = torch.tensor(smpl_params['global_orient'])
        tracking_info['smplx_coeffs']['body_pose'] = torch.tensor(smpl_params['body_pose'].reshape(-1, 3))
        tracking_info['smplx_coeffs']['shape'] = torch.tensor(smpl_params['betas'])
        tracking_info['smplx_coeffs']['left_hand_pose'] = torch.tensor(smpl_params['left_hand_pose'].reshape(-1, 3))
        tracking_info['smplx_coeffs']['right_hand_pose'] = torch.tensor(smpl_params['right_hand_pose'].reshape(-1, 3))

        tracking_info['flame_coeffs']['has_flame'] += 0.1
        tracking_info['smplx_coeffs']['has_body'] += 0.1

        # keypoints
        tracking_info['smpl_kp'] = True
        tracking_info['smpl_kp3d'] = torch.tensor(keypoints_3d)
        tracking_info['smpl_kp2d'] = torch.tensor(keypoints_2d)
        tracking_info['dwpose_kp3d'] = torch.zeros((134, 4))
        dwpose_kp2d = torch.tensor(keypoints_2d_wb, dtype=torch.float32)
        dwpose_kp2d[8, 2] = 0   # exclude left hip
        dwpose_kp2d[11, 2] = 0  # exclude right hip
        tracking_info['dwpose_kp2d'] = dwpose_kp2d

        img_patch = torch.tensor(img_patch_rgba[:3, :, :], dtype=torch.float32)
        mask_patch = torch.tensor((img_patch_rgba[3:, :, :]).clip(0, 1))

        # photo_image
        photo_image = img_patch
        # Full-body convex hull mask (1=background, 0=person): union of per-part hulls
        # (body+foot, face, left hand, right hand) to match the full-SMPLX photometric renderer.
        # keypoints_2d_wb layout (134): body+foot[0:24], face[24:92], left hand[92:113], right hand[113:134].
        fullbody_mask = np.ones((self.photo_image_size, self.photo_image_size), dtype=np.uint8)
        for part_start, part_end in [(0, 24), (24, 92), (92, 113), (113, 134)]:
            part_lmks = keypoints_2d_wb[part_start:part_end, :2]
            part_conf = keypoints_2d_wb[part_start:part_end, 2]
            valid_lmks = part_lmks[part_conf > 0.0]
            if len(valid_lmks) >= 3:
                part_px = (valid_lmks * self.photo_image_size).astype(np.int32)
                hull = cv2.convexHull(part_px)
                cv2.fillConvexPoly(fullbody_mask, hull, 0)
        tracking_info['fullbody_mask'] = torch.tensor(fullbody_mask, dtype=torch.float32).unsqueeze(0)

        # resize
        source_image = img_patch
        ehm_source_image = source_image
        source_image = torchvision.transforms.functional.resize(source_image, (518, 518), antialias=True)
        source_mask = torchvision.transforms.functional.resize(mask_patch, (518, 518), antialias=True)

        target_image = torchvision.transforms.functional.resize(img_patch, (512, 512), antialias=True)
        target_mask = torchvision.transforms.functional.resize(source_mask, (512, 512), antialias=True)

        # camera
        view_matrix, full_proj_matrix = get_full_proj_matrix(tracking_info['w2c_cam'], 1/24)

        tracking_info['render_cam_params'] = {
            "world_view_transform": view_matrix, "full_proj_transform": full_proj_matrix,
            'tanfovx': 1 / 24, 'tanfovy': 1 / 24,
            'image_height': 512, 'image_width': 512,
            'camera_center': tracking_info['c2w_cam'][:3, 3]
        }

        # output
        tracking_info['image'] = source_image
        tracking_info['mask'] = source_mask
        tracking_info['ehm_image'] = ehm_source_image
        tracking_info['photo_image'] = photo_image
        tracking_info['target_image'] = target_image
        tracking_info['target_mask'] = target_mask
        tracking_info['image_name'] = data.get('image_name', os.path.basename(img_path))
        tracking_info['id'] = data['id']

        return tracking_info

    def build_tracking_info(self, annot):
        tracking_info = {}

        sp = annot['smplx_params']
        idp = annot['id_params']

        raw_shape = idp['smplx_shape']
        if len(raw_shape) >= 200:
            smplx_shape = raw_shape[:200].copy()
        else:
            smplx_shape = np.concatenate([raw_shape, np.zeros(200 - len(raw_shape), dtype=np.float32)])

        tracking_info['smplx_coeffs'] = {
            'global_pose': torch.tensor(sp['global_pose']),
            'body_pose': torch.tensor(sp['body_pose']),
            'left_hand_pose': torch.tensor(sp['left_hand_pose']),
            'right_hand_pose': torch.tensor(sp['right_hand_pose']),
            'exp': torch.tensor(sp['expr']),
            'camera_RT_params': torch.tensor(sp['camera_RT_params']),
            'shape': torch.tensor(smplx_shape),
            'joints_offset': torch.tensor(idp['joints_offset']).squeeze(0),
            'hmr_pose': torch.tensor(sp['body_pose']),
            'has_hand': int(annot['hand_valid']),
            'has_body': int(annot['pose_valid']),
        }

        fp = annot['flame_params']
        tracking_info['flame_coeffs'] = {
            'jaw_params': torch.tensor(fp['jaw_params']),
            'eyelid_params': torch.tensor(fp['eyelid_params']),
            'expression_params': torch.tensor(fp['expression_params']),
            'shape_params': torch.tensor(idp['flame_shape']),
            'eye_pose_params': torch.zeros(6, dtype=torch.float32),
            'pose_params': torch.tensor(fp['pose_params']),
            'has_flame': 1,
        }

        cp = annot['camera_params']
        tracking_info['camera_params'] = {
            'focal': torch.tensor(cp['focal']),
            'princpt': torch.tensor(cp['princpt']),
        }

        RT = tracking_info['smplx_coeffs']['camera_RT_params']
        c2c_mat = torch.tensor([[-1, 0, 0, 0],
                                [ 0,-1, 0, 0],
                                [ 0, 0, 1, 0],
                                [ 0, 0, 0, 1]], dtype=torch.float32)
        RT_mat = torch.eye(4, dtype=torch.float32)
        RT_mat[:3, :4] = RT
        w2c_cam = RT_mat
        c2w_cam = torch.linalg.inv(w2c_cam)
        tracking_info['smplx_coeffs']['camera_RT_params'] = torch.matmul(c2c_mat, RT_mat)[:3, :4]
        tracking_info['w2c_cam'] = w2c_cam
        tracking_info['c2w_cam'] = c2w_cam

        return tracking_info