"""MPVPE / PA-MPVPE (all, body, hand, face) and the face-valid aperture-ratio error
(EAR / LAR -> a_eye / a_lip), taken from SMPLFX_Evaluation
common/utils/{evaluator,transforms,eval_utils,human_models}.py."""
import os.path as osp
import pickle

import numpy as np


# ---- common/utils/transforms.py
def rigid_transform_3D(A, B):
    n, dim = A.shape
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    H = np.dot(np.transpose(A - centroid_A), B - centroid_B) / n
    U, s, V = np.linalg.svd(H)
    R = np.dot(np.transpose(V), np.transpose(U))
    if np.linalg.det(R) < 0:
        s[-1] = -s[-1]
        V[2] = -V[2]
        R = np.dot(np.transpose(V), np.transpose(U))

    varP = np.var(A, axis=0).sum()
    c = 1 / varP * np.sum(s)

    t = -np.dot(c * R, np.transpose(centroid_A)) + np.transpose(centroid_B)
    return c, R, t


def rigid_align(A, B):
    c, R, t = rigid_transform_3D(A, B)
    A2 = np.transpose(np.dot(c * R, np.transpose(A))) + t
    return A2


# ---- common/utils/eval_utils.py
def project(verts3d, focal, princpt):
    """Pinhole project (N, 3) cam-space verts to (N, 2) image points."""
    z = verts3d[:, 2].clip(min=1e-6)
    x = verts3d[:, 0] / z * focal[0] + princpt[0]
    y = verts3d[:, 1] / z * focal[1] + princpt[1]
    return np.stack([x, y], axis=-1)


def validate_within_img(img_shape, points):
    """Bool mask: True for points inside (h, w) image bounds."""
    h, w = img_shape
    return np.logical_and(
        np.logical_and(0 < points[:, 0], points[:, 0] < w),
        np.logical_and(0 < points[:, 1], points[:, 1] < h),
    )


# ---- common/utils/human_models.py (SMPLX, the indices the PVE metrics use)
class SMPLX:
    """J_regressor and face (FLAME) vertex ids come from the SMFLIX layer; they are
    identical to SMPL-X's J_regressor and SMPL-X__FLAME_vertex_ids.npy."""

    def __init__(self, layer, eval_asset_path='assets/body_models'):
        self.vertex_num = 10475
        with open(osp.join(eval_asset_path, 'MANO_SMPLX_vertex_ids.pkl'), 'rb') as f:
            self.hand_vertex_idx = pickle.load(f, encoding='latin1')
        self.face_vertex_idx = layer.flame_ids.cpu().numpy()
        self.body_vertex_idx = np.load(osp.join(eval_asset_path, 'body_verts_smplx.npy'))
        self.J_regressor = layer.J_regressor.cpu().numpy()
        self.J_regressor_idx = {'pelvis': 0, 'lwrist': 20, 'rwrist': 21, 'neck': 12, 'leye': 23, 'reye': 24}
        # static-51 face landmark embedding (eyebrow/lip corrections already in the layer)
        self.lmk_vert_idx = np.asarray(layer.faces, dtype=np.int64)[layer.lmk_faces_idx.cpu().numpy()]  # (51, 3)
        self.lmk_bary     = layer.lmk_bary_coords.cpu().numpy()                                       # (51, 3)


# ---- common/utils/eval_utils.py (EAR / LAR -> aperture ratio a, paper Eq. 10)
# Each entry: ([(upper, lower), ...] landmark pairs, (corner, corner) width pair).
EYE_PAIRS = {
    'right': ([(20, 24), (21, 23)], (19, 22)),
    'left':  ([(26, 30), (27, 29)], (25, 28)),
}
LIP_PAIRS = ([(44, 50), (45, 49), (46, 48)], (43, 47))

# Cumulative thresholds t (paper Eq. 17): 0.05 steps over the annotated ranges.
A_LIP_THRESHOLDS = np.round(np.arange(0.05, 0.35 + 1e-9, 0.05), 2)
A_EYE_THRESHOLDS = np.round(np.arange(0.10, 0.40 + 1e-9, 0.05), 2)


def regress_landmarks(mesh, lmk_vert_idx, lmk_bary):
    """Barycentric face landmarks on a full mesh. (V,3) -> (51,3)."""
    return np.einsum('lki,lk->li', mesh[lmk_vert_idx], lmk_bary)


def compute_aperture_ratio(L, pairs, width_pair):
    """a = sum_i ||x_top_i - x_bot_i|| / (N * ||x_lc - x_rc||)."""
    num = sum(np.linalg.norm(L[t] - L[b]) for t, b in pairs)
    den = len(pairs) * np.linalg.norm(L[width_pair[0]] - L[width_pair[1]])
    return num / max(den, 1e-9)


def compute_a_eye(L):
    """a_eye = (a_L + a_R) / 2."""
    return float(np.mean([compute_aperture_ratio(L, p, w) for p, w in EYE_PAIRS.values()]))


def compute_a_lip(L):
    return float(compute_aperture_ratio(L, *LIP_PAIRS))


# ---- common/utils/evaluator.py (MPVPE part)
class Evaluator:
    def __init__(self, smpl_x, pretty_name=''):
        self.smpl_x      = smpl_x
        self.pretty_name = pretty_name
        self.eval_result = {
            'pa_mpvpe_all': [], 'pa_mpvpe_body': [], 'pa_mpvpe_hand': [], 'pa_mpvpe_face': [],
            'mpvpe_all':    [], 'mpvpe_body':    [], 'mpvpe_hand':    [], 'mpvpe_face':    [],
            # face-valid samples only: GT aperture ratio a and error eps = |a_gt - a_pred|
            'a_eye_gt': [], 'eps_eye': [], 'a_lip_gt': [], 'eps_lip': [],
        }
        self.n_samples = 0

    def evaluate(self, gt_mesh, pred_mesh, cam_param, img_shape, face_valid=0):
        """Compute metrics for one (gt, pred) pair and append to self.eval_result.

        Args:
            gt_mesh   : (V, 3) np.ndarray, cam-space.
            pred_mesh : (V, 3) np.ndarray, same cam-space as GT.
            cam_param : {'focal': (2,), 'princpt': (2,)} — GT cam.
            img_shape : (h, w) — used for in-image validity filtering.
        """
        smpl_x = self.smpl_x

        # Project for in-image validity
        focal, princpt = cam_param['focal'], cam_param['princpt']
        mesh_gt_proj = project(gt_mesh, focal, princpt)

        mesh_valid   = validate_within_img(img_shape, mesh_gt_proj)
        mlhand_valid = mesh_valid[smpl_x.hand_vertex_idx['left_hand']]
        mrhand_valid = mesh_valid[smpl_x.hand_vertex_idx['right_hand']]
        mface_valid  = mesh_valid[smpl_x.face_vertex_idx]

        mesh_gt_face  = gt_mesh  [smpl_x.face_vertex_idx]
        mesh_out_face = pred_mesh[smpl_x.face_vertex_idx]

        # SMPLX joint regressions on both meshes (for root/wrist/neck alignment)
        j_out = np.dot(smpl_x.J_regressor, pred_mesh)
        j_gt  = np.dot(smpl_x.J_regressor, gt_mesh)
        pelvis = smpl_x.J_regressor_idx['pelvis']
        lwrist = smpl_x.J_regressor_idx['lwrist']
        rwrist = smpl_x.J_regressor_idx['rwrist']
        neck   = smpl_x.J_regressor_idx['neck']

        # ---- PA-MPVPE / MPVPE (all)
        mesh_out_pa_align = rigid_align(pred_mesh, gt_mesh)
        self.eval_result['pa_mpvpe_all'].append(np.sqrt(np.sum((mesh_out_pa_align - gt_mesh) ** 2, 1))[mesh_valid].mean() * 1000)

        mesh_out_root_align = pred_mesh - j_out[pelvis, None, :] + j_gt [pelvis, None, :]
        self.eval_result['mpvpe_all'].append(np.sqrt(np.sum((mesh_out_root_align - gt_mesh) ** 2, 1))[mesh_valid].mean() * 1000)

        # ---- PA-MPVPE / MPVPE (body)
        mesh_gt_body  = gt_mesh  [smpl_x.body_vertex_idx]
        mesh_out_body = pred_mesh[smpl_x.body_vertex_idx]
        mbody_valid   = mesh_valid[smpl_x.body_vertex_idx]

        mesh_out_body_pa_align   = rigid_align(mesh_out_body, mesh_gt_body)
        mesh_out_body_root_align = mesh_out_body - j_out[pelvis, None, :] + j_gt[pelvis, None, :]
        if mbody_valid.sum():
            self.eval_result['pa_mpvpe_body'].append(np.sqrt(np.sum((mesh_out_body_pa_align   - mesh_gt_body) ** 2, 1))[mbody_valid].mean() * 1000)
            self.eval_result['mpvpe_body']   .append(np.sqrt(np.sum((mesh_out_body_root_align - mesh_gt_body) ** 2, 1))[mbody_valid].mean() * 1000)

        # ---- PA-MPVPE (hand)
        mesh_gt_lhand  = gt_mesh  [smpl_x.hand_vertex_idx['left_hand']]
        mesh_out_lhand = pred_mesh[smpl_x.hand_vertex_idx['left_hand']]
        mesh_gt_rhand  = gt_mesh  [smpl_x.hand_vertex_idx['right_hand']]
        mesh_out_rhand = pred_mesh[smpl_x.hand_vertex_idx['right_hand']]
        mesh_out_lhand_pa_align = rigid_align(mesh_out_lhand, mesh_gt_lhand)
        mesh_out_rhand_pa_align = rigid_align(mesh_out_rhand, mesh_gt_rhand)
        pa_h = []
        if mlhand_valid.sum():
            pa_h.append(np.sqrt(np.sum((mesh_out_lhand_pa_align - mesh_gt_lhand) ** 2, 1))[mlhand_valid].mean() * 1000)
        if mrhand_valid.sum():
            pa_h.append(np.sqrt(np.sum((mesh_out_rhand_pa_align - mesh_gt_rhand) ** 2, 1))[mrhand_valid].mean() * 1000)
        if pa_h:
            self.eval_result['pa_mpvpe_hand'].append(np.mean(pa_h))

        # ---- MPVPE (hand, wrist-aligned)
        mesh_out_lhand_wrist_align = mesh_out_lhand - j_out[lwrist, None, :] + j_gt [lwrist, None, :]
        mesh_out_rhand_wrist_align = mesh_out_rhand - j_out[rwrist, None, :] + j_gt [rwrist, None, :]
        m_h = []
        if mlhand_valid.sum():
            m_h.append(np.sqrt(np.sum((mesh_out_lhand_wrist_align - mesh_gt_lhand) ** 2, 1))[mlhand_valid].mean() * 1000)
        if mrhand_valid.sum():
            m_h.append(np.sqrt(np.sum((mesh_out_rhand_wrist_align - mesh_gt_rhand) ** 2, 1))[mrhand_valid].mean() * 1000)
        if m_h:
            self.eval_result['mpvpe_hand'].append(np.mean(m_h))

        # ---- PA-MPVPE / MPVPE (face, neck-aligned)
        mesh_out_face_pa_align = rigid_align(mesh_out_face, mesh_gt_face)

        if mface_valid.sum():
            self.eval_result['pa_mpvpe_face'].append(np.sqrt(np.sum((mesh_out_face_pa_align - mesh_gt_face) ** 2, 1))[mface_valid].mean() * 1000)

        mesh_out_face_aligned = mesh_out_face - j_out[neck, None, :] + j_gt [neck, None, :]

        if mface_valid.sum():
            self.eval_result['mpvpe_face'].append(np.sqrt(np.sum((mesh_out_face_aligned - mesh_gt_face) ** 2, 1))[mface_valid].mean() * 1000)

        # ---- Aperture ratio a (eye / lip), gated on the GT face-valid flag.
        # Scale/rotation invariant, so computed on the raw (unaligned) meshes.
        if face_valid:
            L_gt  = regress_landmarks(gt_mesh,   smpl_x.lmk_vert_idx, smpl_x.lmk_bary)
            L_out = regress_landmarks(pred_mesh, smpl_x.lmk_vert_idx, smpl_x.lmk_bary)
            a_eye_gt, a_lip_gt = compute_a_eye(L_gt), compute_a_lip(L_gt)
            self.eval_result['a_eye_gt'].append(a_eye_gt)
            self.eval_result['eps_eye'].append(abs(a_eye_gt - compute_a_eye(L_out)))
            self.eval_result['a_lip_gt'].append(a_lip_gt)
            self.eval_result['eps_lip'].append(abs(a_lip_gt - compute_a_lip(L_out)))

        self.n_samples += 1

    def print_eval_result(self, save_path=None):
        """Print averaged metrics. If `save_path` is given, also write to file."""
        er = self.eval_result

        def avg(k, scale=1.0):
            v = er.get(k, [])
            return float(np.mean(v)) * scale if len(v) else float('nan')

        lines = [
            self.pretty_name,
            f'N={self.n_samples}  (n={len(er.get("mpvpe_face", []))})',
            f'PA PVE (All):   {avg("pa_mpvpe_all"):.2f} mm',
            f'PA PVE (Body):  {avg("pa_mpvpe_body"):.2f} mm',
            f'PA PVE (Hands): {avg("pa_mpvpe_hand"):.2f} mm',
            f'PA PVE (Face):  {avg("pa_mpvpe_face"):.2f} mm',
            '',
            f'PVE (All):   {avg("mpvpe_all"):.2f} mm',
            f'PVE (Body):  {avg("mpvpe_body"):.2f} mm',
            f'PVE (Hands): {avg("mpvpe_hand"):.2f} mm',
            f'PVE (Face):  {avg("mpvpe_face"):.2f} mm',
        ]

        # ---- Cumulative aperture-ratio error (paper Eq. 17), x1e-3
        lines += ['', f'Face-valid samples: n={len(er["eps_eye"])}',
                  'Cumulative aperture-ratio error eps (x1e-3)']
        sweeps = [('Lip opening', 'lip', '>=', A_LIP_THRESHOLDS),
                  ('Lip closure', 'lip', '<=', A_LIP_THRESHOLDS[::-1]),
                  ('Eye opening', 'eye', '>=', A_EYE_THRESHOLDS),
                  ('Eye closure', 'eye', '<=', A_EYE_THRESHOLDS[::-1])]
        for title, r, op, ths in sweeps:
            a_gt = np.asarray(er[f'a_{r}_gt'])
            eps  = np.asarray(er[f'eps_{r}'])
            lines += ['', f'{title} (a_{r}_gt {op} t)', f'{"t":<6} {"eps_" + r:>9}']
            for t in ths:
                mask = a_gt >= t if op == '>=' else a_gt <= t
                m = f'{eps[mask].mean() * 1000:.2f}' if mask.any() else 'nan'
                lines.append(f'{t:<6.2f} {m:>9}')

        for ln in lines:
            print(ln)
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                for ln in lines:
                    f.write(ln + '\n')
