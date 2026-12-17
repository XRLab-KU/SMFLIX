import os
import torch
import argparse
import lightning
from datetime import datetime
from models.pipeline.trainer import OurPipeline

from data.train.build_dataset import build_dataset
from utils.general_utils import (
    ConfigDict, device_parser, add_extra_cfgs
)
import shutil

import sys

# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# log_path=os.path.join('outputs',  timestamp)
# os.makedirs(log_path, exist_ok=True)
# log_file = os.path.join(log_path, "train.log")
# sys.stdout = open(log_file, "w")
# sys.stderr = sys.stdout

def load_smirk_generator(smflix_model):
    # Initialize face_generator from SMIRK pretrained weights
    smirk_ckpt_path = 'pretrained_models/SMIRK_em1.pt'
    assert os.path.exists(smirk_ckpt_path), f'SMIRK checkpoint not found: {smirk_ckpt_path}.'
    _smirk_state = torch.load(smirk_ckpt_path, map_location='cpu', weights_only=True)
    _gen_state = {
        k[len('smirk_generator.'):]: v
        for k, v in _smirk_state.items() if k.startswith('smirk_generator.')
    }
    smflix_model.face_generator.load_state_dict(_gen_state, strict=True)
    print('Loaded face_generator from SMIRK_em1.pt (smirk_generator).')

def train( config_name, smflix_basemodel, devices, data_root=None):
    # build config
    # if torch.distributed.is_available():
    #     torch.distributed.init_process_group(backend="nccl")
    meta_cfg = ConfigDict(
        model_config_path=os.path.join('configs', f'{config_name}.yaml')
    )
    if data_root is not None:
        meta_cfg.update('DATASET', dict(meta_cfg['DATASET'], root=data_root))
    meta_cfg = add_extra_cfgs(meta_cfg)
    lightning.fabric.seed_everything(10)
    target_devices = device_parser(devices)
    init_iter = 1
    print(str(meta_cfg))
    # setup model and optimizer

    ##########################################################
    ## --------- Dataload  ---------
    # load dataset
    # train_dataset = build_web_tracked_data(cfg_dataset=meta_cfg.DATASET, split='train')
    # val_dataset = build_web_tracked_data(cfg_dataset=meta_cfg.DATASET, split='valid')
    train_dataset = build_dataset(cfg=meta_cfg, split='train')
    val_dataset = build_dataset(cfg=meta_cfg, split='valid')
    ##########################################################

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Fixed by SH Heo: num_workers=0 for Windows (local function can't be pickled for multiprocessing)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=meta_cfg.TRAIN.batch_size, num_workers=meta_cfg.TRAIN.num_workers, shuffle=True,
    ) # meta_cfg.TRAIN.batch_size
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=meta_cfg.TRAIN.val_batch_size, num_workers=meta_cfg.TRAIN.num_workers, shuffle=False,
    ) # meta_cfg.TRAIN.batch_size
    _dump_path=os.path.join('outputs',  timestamp)
    os.makedirs(_dump_path, exist_ok=True)
    shutil.copy(os.path.join('configs', f'{config_name}.yaml'), os.path.join(_dump_path, 'config.yaml'))

    smflix_model = OurPipeline(meta_cfg, train_dataloader, val_dataloader, target_devices, dump_dir=_dump_path)

    if smflix_basemodel is not None:
        assert os.path.exists(smflix_basemodel), f'Base model not found: {smflix_basemodel}.'
        _state=torch.load(smflix_basemodel, map_location='cpu', weights_only=True)

        ckpt_backbone = _state['backbone']
        model_backbone = smflix_model.backbone.state_dict()
        backbone_compatible = all(
            ckpt_backbone[k].shape == model_backbone[k].shape
            for k in model_backbone if k in ckpt_backbone
        )
        if backbone_compatible:
            smflix_model.backbone.load_state_dict(ckpt_backbone, strict=False)
            print('Loaded backbone from smflix_basemodel.')
        else:
            print('[WARN] Backbone shape mismatch — keeping backbone_ckpt weights.')

        ckpt_head = _state['head']
        model_head = smflix_model.head.state_dict()

        # Expand checkpoint decoder keys to current (body_hand + face) layout
        has_current = any(k.startswith('body_hand_transformer.') for k in ckpt_head)
        has_3dec = any(k.startswith('body_transformer.') for k in ckpt_head)
        has_1dec = any(k.startswith('transformer.') for k in ckpt_head)
        if not has_current:
            expanded = {}
            if has_3dec:
                # Old 3-decoder ckpt: body_transformer + hand_transformer -> body_hand_transformer
                # Prefer body_transformer weights for the merged body_hand_transformer.
                for k, v in ckpt_head.items():
                    if k.startswith('body_transformer.'):
                        suffix = k[len('body_transformer.'):]
                        expanded['body_hand_transformer.' + suffix] = v.clone()
                    elif k.startswith('hand_transformer.'):
                        # Drop: body_transformer counterpart already mapped above
                        continue
                    else:
                        expanded[k] = v
                print('Mapped body_transformer weights to body_hand_transformer (hand_transformer dropped).')
            elif has_1dec:
                # Single decoder ckpt: replicate to body_hand + face
                for k, v in ckpt_head.items():
                    if k.startswith('transformer.'):
                        suffix = k[len('transformer.'):]
                        expanded['body_hand_transformer.' + suffix] = v.clone()
                        expanded['face_transformer.' + suffix] = v.clone()
                    else:
                        expanded[k] = v
                print('Replicated single decoder weights to body_hand/face transformers.')
            if expanded:
                ckpt_head = expanded

        filtered = {
            k: v for k, v in ckpt_head.items()
            if k in model_head and v.shape == model_head[k].shape
        }
        skipped = [k for k in ckpt_head if k in model_head and ckpt_head[k].shape != model_head[k].shape]
        smflix_model.head.load_state_dict(filtered, strict=False)
        if skipped:
            print(f'[WARN] Skipped {len(skipped)} head keys (shape mismatch): {skipped}')
        print(f'Loaded {len(filtered)}/{len(ckpt_head)} head keys from smflix_basemodel.')

        if 'face_generator' in _state:
            smflix_model.face_generator.load_state_dict(_state['face_generator'], strict=False)
            print('Loaded face_generator from smflix_basemodel.')
        else:
            # Base model without face_generator (e.g. PEAR-H): initialize it from SMIRK
            load_smirk_generator(smflix_model)
    else:
        # No base model: initialize face_generator from SMIRK pretrained weights
        load_smirk_generator(smflix_model)

    smflix_model.run_fit()


if __name__ == "__main__":
    # import warnings
    # from tqdm.std import TqdmExperimentalWarning
    # warnings.simplefilter("ignore", category=TqdmExperimentalWarning, lineno=0, append=False)
    # build args  
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_name', '-c', default='train', type=str)
    parser.add_argument('--devices', '-d', default='0', type=str)
    parser.add_argument('--smflix_model', default='pretrained_models/pear_model.pt', type=str, help='checkpoint to start from (default: PEAR-H)')
    parser.add_argument('--data_root', default=None, type=str, help='SMFLIX-Set root (overrides DATASET.root)')
    args = parser.parse_args()
    print("Command Line Args: {}".format(args))
    # launch
    torch.set_float32_matmul_precision('high')
    train(args.config_name, args.smflix_model, args.devices, args.data_root)