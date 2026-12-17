"""Eval driver: match pred SMFLIX params (eval/infer.py JSON) to PEAR GT and compute
MPVPE / PA-MPVPE. Taken from SMPLFX_Evaluation/test.py (smplxf path only).

Pred JSON format — dict[image_name -> list of per-person records], matched to GT
via PEAR `ann.id`:
    {"<file_name>": [{"id": <ann.id>,
                      "smflix_params": {"root_pose": [3], "body_pose": [63],
                                        "lhand_pose": [45], "rhand_pose": [45],
                                        "shape": [200], "cam_trans": [3],
                                        "jaw_params": [3], "eyelid_params": [2],
                                        "expression_params": [50], "shape_params": [300]}}, ...], ...}

All datasets are pooled into one Evaluator, so eval.txt is the mean over all frames.

Usage (from the repo root):
    python -m eval.infer --data_root /path/to/SMFLIX-Set
    python -m eval.test  --data_root /path/to/SMFLIX-Set
    (reads <pred_dir>/<dataset>/smflix_params.json, writes <output_dir>/eval.txt;
     both default to outputs/eval)
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from smflix import SMFLIX
from eval.metrics import Evaluator, SMPLX
from data.datasets.SMPLFX_BASE       import SMPLFX_BASE
from data.datasets.UBODY_SMPLFX      import UBODY_SMPLFX
from data.datasets.MotionX_SMPLFX    import MotionX_SMPLFX
from data.datasets.SignAvatar_SMPLFX import SignAvatar_SMPLFX
from data.datasets.Talkshow_SMPLFX   import Talkshow_SMPLFX


GT_DATASETS = {
    'ubody':      UBODY_SMPLFX,
    'motionx':    MotionX_SMPLFX,
    'signavatar': SignAvatar_SMPLFX,
    'talkshow':   Talkshow_SMPLFX,
}

DATA_DIRS = {
    'ubody':      'UBody',
    'motionx':    'Motion-X++',
    'signavatar': 'SignAvatar',
    'talkshow':   'Talkshow',
}


def collate_smplxf(samples):
    """Collate __getitem__ outputs into a batch dict.

    `smplxf_params` keys → batched torch tensors (B, ...). Non-tensor fields
    (image_name, ann_id, img_shape, cam_param) stay as Python lists.
    Module-level so DataLoader (incl. spawn) can pickle.
    """
    batched = {
        k: torch.from_numpy(np.stack([s['smplxf_params'][k] for s in samples]))
        for k in samples[0]['smplxf_params'].keys()
    }
    return {
        'smplxf_params': batched,
        'image_name':    [s['image_name'] for s in samples],
        'ann_id':        [s['ann_id']     for s in samples],
        'img_shape':     [s['img_shape']  for s in samples],
        'cam_param':     [s['cam_param']  for s in samples],
        'face_valid':    [s['face_valid'] for s in samples],
    }


def build_pred_mesh_smplxf_batch(layer, params_list, device):
    """SMFLIX batched forward → (B, V, 3) torch.Tensor on `device`.

    Each entry in `params_list` is a pred record's `smflix_params` dict.
    """
    B = len(params_list)

    def stack(key, shape):
        arrs = [np.asarray(p[key], dtype=np.float32).reshape(shape) for p in params_list]
        return torch.from_numpy(np.stack(arrs)).to(device, non_blocking=True)

    with torch.no_grad():
        out = layer(
            betas           = stack('shape',             (-1,)),
            betas_head      = stack('shape_params',      (-1,)),
            global_orient   = stack('root_pose',         (3,)),
            body_pose       = stack('body_pose',         (-1,)),
            left_hand_pose  = stack('lhand_pose',        (-1,)),
            right_hand_pose = stack('rhand_pose',        (-1,)),
            jaw_pose        = stack('jaw_params',        (3,)),
            leye_pose       = torch.zeros(B, 3).to(device),
            reye_pose       = torch.zeros(B, 3).to(device),
            expression      = stack('expression_params', (-1,)),
            eyelid          = stack('eyelid_params',     (2,)),
            transl          = torch.zeros(B, 3).to(device),  # cam_trans applied below w/ PEAR R
            return_verts=True,
        )
    # PEAR camera: apply fixed R = diag(-1,-1,1) before adding cam_trans, then flip
    # back to render convention — (v * FLIP + T) * FLIP (render_pred.py / render.py
    # prepare_render_pear). Only a global translation, so metrics are unaffected.
    cam_trans = stack('cam_trans', (3,))
    flip = cam_trans.new_tensor([-1.0, -1.0, 1.0])
    return (out.vertices * flip + cam_trans[:, None, :]) * flip  # (B, V, 3)


def main():
    parser = argparse.ArgumentParser(description='Pred vs GT evaluation (MPVPE)')
    parser.add_argument('--datasets',         nargs='+', choices=list(GT_DATASETS),
                        default=['ubody', 'motionx', 'talkshow', 'signavatar'])
    parser.add_argument('--data_root',        required=True)
    parser.add_argument('--human_model_path', type=str, default='assets')
    parser.add_argument('--pred_dir',         default='outputs/eval')
    parser.add_argument('--output_dir',       default='outputs/eval')
    parser.add_argument('--data_split',       default='test')
    parser.add_argument('--device',           default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size',       type=int, default=1024)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # match GT SMFLIX config except num_betas=200 (pred body shape is 200-d);
    # NUM_BETAS_HEAD / NUM_EXPRESSION_COEFFS are shared by all datasets (SMPLFX_BASE)
    pred_layer = SMFLIX(
        model_path=osp.join(args.human_model_path, 'SMFLIX'),
        gender='neutral',
        use_pca=False,
        flat_hand_mean=False,
        num_betas=200,
        num_betas_head=SMPLFX_BASE.NUM_BETAS_HEAD,
        num_expression_coeffs=SMPLFX_BASE.NUM_EXPRESSION_COEFFS,
        create_eyelid=True,
        add_teeth=False,
        use_face_contour=False,
        ext='npz',
    ).to(args.device).eval()

    evaluator = None  # one Evaluator for all datasets → mean over all frames
    for ds in args.datasets:
        evaluator = run_dataset(args, ds, pred_layer, evaluator)

    evaluator.pretty_name = f'All {args.data_split} frames [{", ".join(args.datasets)}]'
    save_path = osp.join(args.output_dir, 'eval.txt')
    evaluator.print_eval_result(save_path=save_path)
    print(f'[eval] result saved to {save_path}')


def run_dataset(args, ds, pred_layer, evaluator):
    # ---- GT dataset ----
    testset = GT_DATASETS[ds](data_root=osp.join(args.data_root, DATA_DIRS[ds]),
                              human_model_path=args.human_model_path,
                              data_split=args.data_split,
                              device=args.device)
    loader = DataLoader(testset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_smplxf)

    # ---- Pred JSON ----
    pred_json = osp.join(args.pred_dir, ds, 'smflix_params.json')
    print(f'[eval] loading pred from {pred_json}')
    with open(pred_json, 'r') as f:
        pred_dict = json.load(f)
    # PEAR ann.id is unique within a JSON but can collide across files,
    # so key by (image_name, ann_id) to avoid wrong-image pred lookups.
    pred_by_pair = {(image_name, int(r['id'])): r['smflix_params']
                    for image_name, records in pred_dict.items() for r in records}
    print(f'[eval] {len(pred_dict)} images, {len(pred_by_pair)} pred records')
    del pred_dict

    # ---- Evaluator (created once, shared across datasets) ----
    if evaluator is None:
        smpl_x = SMPLX(testset.smplxf_layer, eval_asset_path=osp.join(args.human_model_path, 'body_models'))
        evaluator = Evaluator(smpl_x=smpl_x)

    # ---- Match by (image_name, ann.id) and evaluate ----
    n_eval = n_miss = 0
    pbar = tqdm(loader, desc=f'[eval/{ds}]')
    for batch in pbar:
        # 1) GT batched forward (GPU) → (B, V, 3)
        gt_meshes = testset.build_gt_mesh_batch(batch['smplxf_params']).cpu().numpy()

        # 2) Lookup matched pred entries
        matched = []   # [(batch_i, pred_params), ...]
        for i in range(len(batch['ann_id'])):
            p = pred_by_pair.get((batch['image_name'][i], batch['ann_id'][i]))
            if p is None:
                n_miss += 1
            else:
                matched.append((i, p))

        # 3) Pred batched forward (matched only) → (B_match, V, 3) numpy
        if matched:
            pred_meshes = build_pred_mesh_smplxf_batch(
                pred_layer, [p for _, p in matched], args.device).cpu().numpy()

        # 4) Evaluate per-sample (numpy; evaluator accumulates lists internally)
        for k, (i, p) in enumerate(matched):
            evaluator.evaluate(
                gt_mesh   = gt_meshes[i],
                pred_mesh = pred_meshes[k],
                cam_param = batch['cam_param'][i],
                img_shape = batch['img_shape'][i],
                face_valid = batch['face_valid'][i],
            )
            n_eval += 1
        pbar.set_postfix(eval=n_eval, miss=n_miss)

    print(f'[eval/{ds}] done. evaluated {n_eval}; missing pred: {n_miss}; gt total: {len(testset)}')
    return evaluator


if __name__ == '__main__':
    main()
