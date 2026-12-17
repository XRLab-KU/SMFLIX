import pickle
import numpy as np
import os.path as osp

import torch
import torch.nn as nn
from pytorch3d.transforms import matrix_to_axis_angle

from smflix import SMFLIX as SMFLIXModel


J14_NAMES = [
    'right_ankle', 'right_knee', 'right_hip',
    'left_hip', 'left_knee', 'left_ankle',
    'right_wrist', 'right_elbow', 'right_shoulder',
    'left_shoulder', 'left_elbow', 'left_wrist',
    'neck', 'head',
]

# EHM_v2-compatible joint name ordering (55 LBS + 68 landmarks + 22 extra = 145)
SMPLX_names = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle',
    'spine3', 'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplx',
    'right_eye_smplx', 'left_index1', 'left_index2', 'left_index3', 'left_middle1', 'left_middle2', 'left_middle3',
    'left_pinky1', 'left_pinky2', 'left_pinky3', 'left_ring1', 'left_ring2', 'left_ring3', 'left_thumb1',
    'left_thumb2', 'left_thumb3', 'right_index1', 'right_index2', 'right_index3', 'right_middle1', 'right_middle2',
    'right_middle3', 'right_pinky1', 'right_pinky2', 'right_pinky3', 'right_ring1', 'right_ring2', 'right_ring3',
    'right_thumb1', 'right_thumb2', 'right_thumb3',
    # 55-122: landmarks (51 static + 17 dynamic contour)
    'right_eye_brow1', 'right_eye_brow2', 'right_eye_brow3', 'right_eye_brow4', 'right_eye_brow5',
    'left_eye_brow5', 'left_eye_brow4', 'left_eye_brow3', 'left_eye_brow2', 'left_eye_brow1',
    'nose1', 'nose2', 'nose3', 'nose4', 'right_nose_2', 'right_nose_1', 'nose_middle', 'left_nose_1', 'left_nose_2',
    'right_eye1', 'right_eye2', 'right_eye3', 'right_eye4', 'right_eye5', 'right_eye6',
    'left_eye4', 'left_eye3', 'left_eye2', 'left_eye1', 'left_eye6', 'left_eye5',
    'right_mouth_1', 'right_mouth_2', 'right_mouth_3', 'mouth_top', 'left_mouth_3', 'left_mouth_2', 'left_mouth_1',
    'left_mouth_5', 'left_mouth_4', 'mouth_bottom', 'right_mouth_4', 'right_mouth_5',
    'right_lip_1', 'right_lip_2', 'lip_top', 'left_lip_2', 'left_lip_1', 'left_lip_3', 'lip_bottom', 'right_lip_3',
    'right_contour_1', 'right_contour_2', 'right_contour_3', 'right_contour_4', 'right_contour_5',
    'right_contour_6', 'right_contour_7', 'right_contour_8', 'contour_middle',
    'left_contour_8', 'left_contour_7', 'left_contour_6', 'left_contour_5', 'left_contour_4',
    'left_contour_3', 'left_contour_2', 'left_contour_1',
    # 123-144: extra joints (22, alphabetical)
    'head_top', 'left_big_toe', 'left_ear', 'left_eye', 'left_heel',
    'left_index', 'left_middle', 'left_pinky', 'left_ring', 'left_small_toe', 'left_thumb',
    'nose', 'right_big_toe', 'right_ear', 'right_eye', 'right_heel',
    'right_index', 'right_middle', 'right_pinky', 'right_ring', 'right_small_toe', 'right_thumb',
]

# smflix VertexJointSelector extra order (21) → EHM_v2 alphabetical extra order (21, excluding head_top)
# smflix: [nose, reye, leye, rear, lear, LBigToe, LSmallToe, LHeel, RBigToe, RSmallToe, RHeel,
#           lthumb, lindex, lmiddle, lring, lpinky, rthumb, rindex, rmiddle, rring, rpinky]
# EHM_v2 (excl head_top): [left_big_toe, left_ear, left_eye, left_heel, left_index, left_middle,
#           left_pinky, left_ring, left_small_toe, left_thumb, nose, right_big_toe, right_ear,
#           right_eye, right_heel, right_index, right_middle, right_pinky, right_ring, right_small_toe, right_thumb]
EXTRA_REORDER = [5, 4, 2, 7, 12, 13, 15, 14, 6, 11, 0, 8, 3, 1, 10, 17, 18, 20, 19, 9, 16]


class SMFLIX(nn.Module):
    def __init__(self, flame_assets_dir, smflix_assets_dir,
                 n_shape=300, n_exp=50, with_texture=False, add_teeth=True,
                 check_pose=True, use_pca=False, num_pca_comps=6, flat_hand_mean=False, uv_size=512,
                 num_body_betas=200, num_head_betas=300, j14_regressor_path=None):
        super().__init__()

        self.smflix = SMFLIXModel(
            model_path=smflix_assets_dir,
            num_betas=num_body_betas,
            num_expression_coeffs=n_exp,
            num_betas_head=num_head_betas,
            use_face_contour=True,
            add_teeth=add_teeth,
            create_eyelid=True,
            use_pca=use_pca,
            flat_hand_mean=flat_hand_mean,
            batch_size=1,
        )

        self.register_buffer('v_template', self.smflix.v_template.clone())
        self.n_body_betas = num_body_betas
        self.n_head_betas = num_head_betas

        # Joint regressor for correcting specific joints (from SMPLX_to_J14.pkl)
        if j14_regressor_path is None:
            j14_regressor_path = osp.join(smflix_assets_dir, 'SMPLX_to_J14.pkl')
        if osp.exists(j14_regressor_path):
            with open(j14_regressor_path, 'rb') as f:
                j14_regressor = pickle.load(f, encoding='latin1')

            source, target = [], []
            for idx, name in enumerate(SMPLX_names):
                if name in J14_NAMES:
                    source.append(idx)
                    target.append(J14_NAMES.index(name))

            self.register_buffer('source_idxs', torch.tensor(source, dtype=torch.long))
            self.register_buffer('target_idxs', torch.tensor(target, dtype=torch.long))
            joint_regressor = torch.from_numpy(np.array(j14_regressor)).to(dtype=torch.float32)
            # Pad for teeth vertices (120) to match smflix output (10475+120=10595)
            if add_teeth:
                joint_regressor = torch.cat([
                    joint_regressor,
                    torch.zeros(joint_regressor.shape[0], 120, dtype=torch.float32)
                ], dim=1)
            self.register_buffer('extra_joint_regressor', joint_regressor)
            self.use_joint_regressor = True
        else:
            self.use_joint_regressor = False

        # Extra joint reorder index (precomputed constant)
        self.register_buffer('_extra_reorder', torch.tensor(EXTRA_REORDER, dtype=torch.long))

    def forward(self, body_param_dict: dict, flame_param_dict: dict = None,
                pose_type='rotmat'):

        # --- Body parameters ---
        shape_params = body_param_dict['shape']                # [B, 200]
        global_pose  = body_param_dict['global_pose']          # [B, 1, 3] or [B, 1, 3, 3]
        body_pose    = body_param_dict['body_pose']            # [B, 21, 3] or [B, 21, 3, 3]
        left_hand    = body_param_dict['left_hand_pose']       # [B, 15, 3]
        right_hand   = body_param_dict['right_hand_pose']      # [B, 15, 3]

        batch_size = shape_params.shape[0]
        device = shape_params.device

        # Pad or truncate body betas to num_body_betas
        if shape_params.shape[-1] < self.n_body_betas:
            shape_params = torch.cat([
                shape_params,
                torch.zeros(batch_size, self.n_body_betas - shape_params.shape[-1], device=device)
            ], dim=1)
        else:
            shape_params = shape_params[:, :self.n_body_betas]

        # Convert rotmat [B,J,3,3] → axis-angle [B,J,3] if needed
        if len(global_pose.shape) == 4:
            global_pose  = matrix_to_axis_angle(global_pose)    # [B,1,3,3] → [B,1,3]
            body_pose    = matrix_to_axis_angle(body_pose)      # [B,21,3,3] → [B,21,3]
            left_hand    = matrix_to_axis_angle(left_hand)      # [B,15,3,3] → [B,15,3]
            right_hand   = matrix_to_axis_angle(right_hand)     # [B,15,3,3] → [B,15,3]

        # Reshape to flat axis-angle: [B, J, 3] → [B, J*3]
        global_orient   = global_pose.reshape(batch_size, -1)     # [B, 3]
        body_pose_flat  = body_pose.reshape(batch_size, -1)       # [B, 63]
        left_hand_flat  = left_hand.reshape(batch_size, -1)       # [B, 45]
        right_hand_flat = right_hand.reshape(batch_size, -1)      # [B, 45]

        # --- FLAME parameters ---
        jaw_pose     = flame_param_dict['jaw_params']          # [B, 3]
        eyelid       = flame_param_dict['eyelid_params']       # [B, 2]
        betas_head   = flame_param_dict['shape_params']        # [B, 300]
        expression   = flame_param_dict['expression_params']   # [B, 50]

        jaw_pose = jaw_pose.reshape(batch_size, 3)
        leye_pose = torch.zeros(batch_size, 3, device=device)
        reye_pose = torch.zeros(batch_size, 3, device=device)

        # Pad or truncate head betas to num_head_betas
        if betas_head.shape[-1] < self.n_head_betas:
            betas_head = torch.cat([
                betas_head,
                torch.zeros(batch_size, self.n_head_betas - betas_head.shape[-1], device=device)
            ], dim=1)
        else:
            betas_head = betas_head[:, :self.n_head_betas]

        # --- smflix forward ---
        output = self.smflix(
            betas=shape_params,
            expression=expression,
            global_orient=global_orient,
            body_pose=body_pose_flat,
            left_hand_pose=left_hand_flat,
            right_hand_pose=right_hand_flat,
            jaw_pose=jaw_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
            eyelid=eyelid,
            betas_head=betas_head,
            return_verts=True,
            pose2rot=True,
        )

        vertices = output.vertices    # [B, V, 3]
        joints_raw = output.joints    # [B, 55+21+68, 3] = [B, 144, 3]

        # --- Rearrange joints: [55+21+68] → [55+68+22] ---
        lbs_joints = joints_raw[:, :55]          # [B, 55, 3]
        extra_21   = joints_raw[:, 55:76]        # [B, 21, 3]
        landmarks  = joints_raw[:, 76:]          # [B, 68, 3]

        # Reorder extra joints to EHM_v2 alphabetical order, prepend head_top as zeros
        head_top = torch.zeros(batch_size, 1, 3, device=device, dtype=vertices.dtype)
        reordered_extra = extra_21[:, self._extra_reorder]   # [B, 21, 3]
        extra_22 = torch.cat([head_top, reordered_extra], dim=1)  # [B, 22, 3]

        joints = torch.cat([lbs_joints, landmarks, extra_22], dim=1)  # [B, 145, 3]

        # --- Joint regressor correction ---
        if self.use_joint_regressor:
            reg_joints = torch.einsum('ji,bik->bjk', self.extra_joint_regressor, vertices)
            replace_idxs = torch.tensor([2, 3, 6, 7, 8, 9, 10, 11, 12, 13], device=device, dtype=torch.long)
            joints[:, self.source_idxs[replace_idxs].long()] = (
                joints[:, self.source_idxs[replace_idxs].long()].detach() * 0.0 +
                reg_joints[:, self.target_idxs[replace_idxs].long()] * 1.0
            )

        return {
            'vertices': vertices,
            'joints': joints,
        }

    def setup_renderer_teeth(self, renderer):
        """Add teeth faces and UV to a BodyRenderer instance."""
        # Teeth geometry faces (already offset by num_verts_orig in smflix)
        num_orig_faces = renderer.faces.shape[1]
        teeth_faces = self.smflix.faces_tensor[num_orig_faces:]  # teeth-only faces
        renderer.faces = torch.cat([renderer.faces, teeth_faces.unsqueeze(0).to(renderer.faces.device)], dim=1)

        # Teeth UV: append teeth_texcoords to existing UV coords
        num_uv_orig = renderer.raw_uvcoords.shape[1]
        teeth_uv = self.smflix.teeth_texcoords.unsqueeze(0).to(renderer.raw_uvcoords.device)
        renderer.raw_uvcoords = torch.cat([renderer.raw_uvcoords, teeth_uv], dim=1)

        # Teeth UV face indices: offset by existing UV vertex count
        teeth_faces_uv = self.smflix.teeth_faces_uv_idx + num_uv_orig
        renderer.uvfaces = torch.cat([renderer.uvfaces, teeth_faces_uv.unsqueeze(0).to(renderer.uvfaces.device)], dim=1)

        # Store teeth UV data for external UV augmentation
        renderer._teeth_texcoords = self.smflix.teeth_texcoords
        renderer._teeth_faces_uv_idx = self.smflix.teeth_faces_uv_idx