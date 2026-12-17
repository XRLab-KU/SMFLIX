import os
import os.path as osp
import argparse
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset, Subset
from pytorch3d.transforms import matrix_to_axis_angle

from utils.general_utils import ConfigDict, add_extra_cfgs, device_parser
from utils.demo_utils import generate_patch_image
from models.pipeline.smflixnet import SMFLIXNet
from eval.test import GT_DATASETS, DATA_DIRS


class CropDataset(Dataset):
    """GT-bbox crops of a GT loader's samples, returning the keys PEAR test.py reads
    (ehm_image, image_name, id). Crop as in PEAR base_dataset (test split): square of side
    scale.max() at center, 256x256, INTER_LINEAR, border 0, RGB, /255."""

    def __init__(self, gt_dataset):
        self.items = [(d['img_path'], d['bbox']['center'], d['bbox']['scale'], d['image_name'], d['ann_id'])
                      for d in gt_dataset.datalist]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, center, scale, image_name, ann_id = self.items[idx]
        image = np.array(Image.open(img_path).convert('RGB'))
        s = float(scale.max())
        img_patch, _, _ = generate_patch_image(image, [center[0] - s / 2, center[1] - s / 2, s, s],
                                               1.0, 0.0, False, (256, 256))
        img_patch = torch.from_numpy(img_patch.transpose(2, 0, 1) / 255.).float()
        return {'ehm_image': img_patch, 'image_name': image_name, 'id': ann_id}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='infer')
    parser.add_argument('--checkpoint', type=str, default='pretrained_models/smflixnet.pt')
    parser.add_argument('--devices', '-d', default='0', type=str)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--datasets', nargs='+', choices=list(GT_DATASETS),
                        default=['ubody', 'motionx', 'talkshow', 'signavatar'])
    parser.add_argument('--data_root', required=True, help='SMFLIX-Set folder')
    parser.add_argument('--split', default='test')
    parser.add_argument('--out_dir', default='outputs/eval', help='<out_dir>/<dataset>/smflix_params.json')
    parser.add_argument('--max_samples', type=int, default=-1, help='Run only the first N samples (quick check).')
    return parser.parse_args()


def main():
    args = parse_args()

    # config
    cfg = ConfigDict(model_config_path=f'configs/{args.config}.yaml')
    cfg = add_extra_cfgs(cfg)
    target_devices = device_parser(args.devices)

    # single GPU
    device = torch.device(f'cuda:{target_devices[0]}')

    print(f'Config: configs/{args.config}.yaml')
    print(f'Checkpoint: {args.checkpoint}')
    print(f'Device: {device}')

    # SMFLIXNet + checkpoint
    ehm_model = SMFLIXNet(cfg)
    _state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    missing, unexpected = ehm_model.backbone.load_state_dict(_state['backbone'], strict=False)
    if missing or unexpected:
        print(f"[WARN] backbone missing keys: {missing}")
        print(f"[WARN] backbone unexpected keys: {unexpected}")
    missing, unexpected = ehm_model.head.load_state_dict(_state['head'], strict=False)
    if missing or unexpected:
        print(f"[WARN] head missing keys: {missing}")
        print(f"[WARN] head unexpected keys: {unexpected}")
    ehm_model.eval().to(device)

    for ds in args.datasets:
        run_dataset(args, ds, ehm_model, device)


def run_dataset(args, ds, ehm_model, device):
    # Dataset + DataLoader
    gt_dataset = GT_DATASETS[ds](osp.join(args.data_root, DATA_DIRS[ds]), 'assets', data_split=args.split)
    test_dataset = CropDataset(gt_dataset)
    if args.max_samples > 0:
        test_dataset = Subset(test_dataset, range(min(args.max_samples, len(test_dataset))))
    val_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Predicted SMPL-X / FLAME params output paths.
    save_dir = osp.join(args.out_dir, ds)
    os.makedirs(save_dir, exist_ok=True)
    jsonl_path = osp.join(save_dir, 'smflix_params.jsonl')
    json_path  = osp.join(save_dir, 'smflix_params.json')
    fout = open(jsonl_path, 'w')
    n_records = 0

    for batch in tqdm(val_loader, desc=f'Inference/{ds}'):
        img_patch = batch['ehm_image'].to(device)

        with torch.no_grad():
            outputs = ehm_model(img_patch)

        B = img_patch.shape[0]

        # ---- Save predicted params (rotmat -> axis-angle for rotation fields)
        body_p  = outputs['body_param']
        flame_p = outputs['flame_param']
        root_aa     = matrix_to_axis_angle(body_p['global_pose']).reshape(B, -1).cpu().numpy()
        body_aa     = matrix_to_axis_angle(body_p['body_pose']).reshape(B, -1).cpu().numpy()
        lhand_aa    = matrix_to_axis_angle(body_p['left_hand_pose']).reshape(B, -1).cpu().numpy()
        rhand_aa    = matrix_to_axis_angle(body_p['right_hand_pose']).reshape(B, -1).cpu().numpy()
        shape_np    = body_p['shape'].cpu().numpy()
        cam_trans_np = outputs['pd_cam'][:, :3, 3].cpu().numpy()
        jaw_np      = flame_p['jaw_params'].cpu().numpy()
        eyelid_np   = flame_p['eyelid_params'].cpu().numpy()
        expr_np     = flame_p['expression_params'].cpu().numpy()
        flame_sh_np = flame_p['shape_params'].cpu().numpy()
        image_names = batch['image_name']
        ids = batch['id']
        for bid in range(B):
            record = {
                'image_name': image_names[bid],
                'id':         int(ids[bid]),
                'smflix_params': {
                    'root_pose':  root_aa[bid].tolist(),
                    'body_pose':  body_aa[bid].tolist(),
                    'lhand_pose': lhand_aa[bid].tolist(),
                    'rhand_pose': rhand_aa[bid].tolist(),
                    'shape':      shape_np[bid].tolist(),
                    'cam_trans':  cam_trans_np[bid].tolist(),
                    'jaw_params':        jaw_np[bid].tolist(),
                    'eyelid_params':     eyelid_np[bid].tolist(),
                    'expression_params': expr_np[bid].tolist(),
                    'shape_params':      flame_sh_np[bid].tolist(),
                },
            }
            fout.write(json.dumps(record) + '\n')
            n_records += 1

    fout.close()
    print(f'[save] {n_records} records -> {jsonl_path}')

    # post-process: jsonl -> dict json (image_name -> list of records)
    merged = {}
    n_merged = 0
    with open(jsonl_path, 'r') as f:
        for line in f:
            r = json.loads(line)
            merged.setdefault(r['image_name'], []).append({
                'id':            r['id'],
                'smflix_params': r['smflix_params'],
            })
            n_merged += 1
    with open(json_path, 'w') as f:
        json.dump(merged, f)
    print(f'[save] dict json -> {json_path}  ({len(merged)} images, {n_merged} records)')

    os.remove(jsonl_path)
    print(f'[save] removed {jsonl_path}')


if __name__ == '__main__':
    main()
