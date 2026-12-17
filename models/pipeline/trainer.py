"""SMFLIX-Net training pipeline, taken from PEAR_SMPLXF models/pipeline/pipeline.py (OurPipeline).

Losses (paper Eq. 4): parameter (SMPL-X / FLAME), keypoint (SMPL 3D/2D + DWPose 2D), face keypoint pair
and body photometric.
"""
import os
import sys
import pickle
from datetime import datetime

import cv2
import joblib
import lightning
import numpy as np
import torch
import torchvision
import torch.distributed as dist
from lightning.fabric.strategies import DDPStrategy
from pytorch3d.renderer import PointLights
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from smflix import SMPL
from models.backbones import ViT
from models.head.smplx_head import SMPLXTransformerDecoderHead
from models.modules.smflix import SMFLIX
from models.pipeline.loss import (Keypoint2DLoss, Keypoint3DLoss, HeadParameterLoss, BodyParameterLoss,
                                  CameraLoss, ParameterLoss, FacePairLoss, PhotometricLoss)
from models.modules.generator.generator import FaceGenerator
from models.modules.generator.masking import masking, transfer_pixels, mesh_based_mask_uniform_faces
from models.modules.renderer.body_renderer import Renderer2 as BodyRenderer
from utils.draw import draw_landmarks
from utils.graphics_utils import GS_Camera
from utils.pipeline_utils import to_tensor
from utils.smplx2smpl_joints import smplx2smpl_joints
from utils.smplx_utils import smplx_joints_to_dwpose

BODY_MODELS = 'assets/body_models'


class OurPipeline():
    def __init__(self, cfg, train_dataloader, val_dataloader, devices, name: str = "Test", init_backbone=True, dump_dir=None):
        super(OurPipeline, self).__init__()
        self.name = name
        self.cfg = cfg
        if dump_dir is None:
            dump_dir = os.path.join('outputs', datetime.now().strftime("%Y%m%d_%H%M%S"))
        self._dump_dir = dump_dir
        self._writer_dir = os.path.join(dump_dir, 'writers')

        # Fixed by SH Heo
        self._total_epochs = cfg.TRAIN.train_epochs
        self._val_interval = cfg.TRAIN.val_interval
        self._save_interval = cfg.TRAIN.save_interval
        self._visual_interval = cfg.TRAIN.visual_interval

        self._debug = False
        self.body_image_size = 1024
        self.head_image_size = 512
        self.device = devices
        self.backbone = ViT(**cfg.BACKBONE)
        self.head = SMPLXTransformerDecoderHead(cfg.HEAD, cfg.TRAIN.batch_size)
        self.optimizer, self.scheduler = self.configure_optimizers()  # backbone  and  decoder head

        self.loss_weight = {'kp3d': 0.05, 'kp2d': 0.01, 'poses_orient': 0.002, 'poses_body': 0.001, 'betas': 0.0005}

        self.normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        if init_backbone:
            # For inference mode with tuned backbone checkpoints, we don't need to initialize the backbone here.
            self._init_backbone()

        # build trainer
        # Fixed by SH Heo: use 'auto' strategy for single GPU (NCCL not supported on Windows)
        if len(devices) > 1:
            _strategy = DDPStrategy(find_unused_parameters=True)
        else:
            _strategy = 'auto'
        self.lightning_fabric = lightning.Fabric(
            accelerator='cuda', strategy=_strategy, devices=devices,
        )
        self.lightning_fabric.launch()

        self.backbone, self.optimizer = self.lightning_fabric.setup(self.backbone, self.optimizer)
        self.head = self.lightning_fabric.setup(self.head)

        # Fixed by SH Heo: disable distributed sampler for single GPU
        _use_dist_sampler = len(devices) > 1
        self.train_dataloader = self.lightning_fabric.setup_dataloaders(train_dataloader, use_distributed_sampler=_use_dist_sampler)
        self.val_dataloader = self.lightning_fabric.setup_dataloaders(val_dataloader, use_distributed_sampler=_use_dist_sampler)

        cameras_kwargs = self.build_cameras_kwargs(cfg.TRAIN.batch_size, focal_length=24)
        self.cameras = GS_Camera(**cameras_kwargs).to(self.lightning_fabric.device)

        # SMFLIX body model; SMPLX_to_J14 joint correction as in PEAR training (assets/SMPLX)
        self.ehm = SMFLIX("assets/FLAME", "assets/SMFLIX",
                          j14_regressor_path=os.path.join(BODY_MODELS, 'SMPLX_to_J14.pkl')).to(self.lightning_fabric.device)
        self.smplx = self.ehm.smflix
        self.v_template = torch.nn.Parameter(self.ehm.v_template, requires_grad=False)
        self.body_renderer = BodyRenderer(BODY_MODELS, self.body_image_size, focal_length=24.0).to(self.lightning_fabric.device)
        self.ehm.setup_renderer_teeth(self.body_renderer)

        # Photometric loss: generator (SMIRK pattern)
        self.photo_image_size = self.cfg.PHOTOMETRIC.photo_image_size
        self.face_generator = FaceGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5)
        self.face_generator = self.lightning_fabric.setup(self.face_generator)
        self.generator_optimizer = torch.optim.Adam(
            self.face_generator.parameters(), lr=self.cfg.OPTIMIZE.photo_lr, betas=(0.5, 0.999)
        )
        self.generator_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.generator_optimizer, T_max=self._total_epochs, eta_min=self.cfg.OPTIMIZE.photo_lr_eta_min
        )
        self.smplx2flame_ind = self.ehm.smflix.flame_ids
        self.photometric_loss = PhotometricLoss()

        # Body photometric: renderer (SMPLX full vertices, photo resolution)
        self.body_photo_renderer = BodyRenderer(BODY_MODELS, image_size=self.photo_image_size, focal_length=24).to(self.lightning_fabric.device)

        self.smplx2smpl = torch.from_numpy(joblib.load(os.path.join(BODY_MODELS, 'smplx2smpl.pkl'))['matrix']).unsqueeze(0).float().to(self.lightning_fabric.device)
        self.smpl = SMPL(os.path.join(BODY_MODELS, 'SMPL_NEUTRAL.pkl'), gender='neutral').to(self.lightning_fabric.device)

        self.J_regressor_extra = torch.tensor(pickle.load(open(os.path.join(BODY_MODELS, 'SMPL_to_J19.pkl'), 'rb'),
                                              encoding='latin1'), dtype=torch.float32).to(self.lightning_fabric.device)

        # Loss layers.
        self.body_params_loss = BodyParameterLoss()
        self.head_params_loss = HeadParameterLoss()
        self.camera_loss = CameraLoss()

        self.keypoint_3d_loss = Keypoint3DLoss(loss_type='l1')
        self.keypoint_2d_loss = Keypoint2DLoss(loss_type='l1')

        self.params_loss = ParameterLoss()
        self.face_pair_loss = FacePairLoss()

        self.metric = torch.nn.L1Loss(reduction='sum')

    def forward_step(self, x: torch.Tensor):
        '''
        Run an inference step on the model.

        ### Args
        - x: torch.Tensor, shape (B, C, H, W)
            - The input image patch.

        ### Returns
        - outputs: Dict
            - 'pd_cam': torch.Tensor, shape (B, 3)
                - The predicted camera parameters.
            - 'pd_params': Dict
                - The predicted body model parameters.
            - 'focal_length': float
        '''
        x = self.normalize(x)

        # 1. Extract features from image.
        #  The input size is 256*256, but ViT needs 256*192. TODO: make this more elegant.
        feats = self.backbone(x[:, :, :, 32:-32])

        # 2. Run the head to predict the body model parameters.
        outputs = self.head(feats)  # pd_params [B,46], pd_cam [B,3]

        return outputs

    def build_cameras_kwargs(self, batch_size, focal_length):
        screen_size = torch.tensor([self.body_image_size, self.body_image_size]).float()[None].repeat(batch_size, 1)
        cameras_kwargs = {
            'principal_point': torch.zeros(batch_size, 2).float(),
            'focal_length': focal_length,
            'image_size': screen_size, 'device': "cuda",
        }
        return cameras_kwargs

    def configure_optimizers(self):
        params_main = filter(lambda p: p.requires_grad, self._params_main())
        optimizer_main = torch.optim.AdamW(lr=self.cfg.OPTIMIZE.learning_rate, weight_decay=0.0001, params=params_main)

        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer_main,
            step_size=self.cfg.OPTIMIZE.step_size,
            gamma=self.cfg.OPTIMIZE.gamma
        )

        return optimizer_main, scheduler

    def prepare_body_photometric(self, pd_smplx_dict, outputs, batch, pd_camera):
        """Prepare body rendered/masked images (no Generator forward), excluding face/hand regions."""
        gt_img = batch['photo_image'].to(self.lightning_fabric.device)

        # A. SMPLX full body vertices
        body_verts = pd_smplx_dict['vertices']

        # B. Differentiable rendering
        rendered_img, rendered_mask = self.body_photo_renderer.render_differentiable(
            body_verts, cameras=pd_camera, image_size=self.photo_image_size
        )

        # C. Screen coords → NDC [-1,1]
        body_screen = self.cameras.perspective_projection(
            body_verts, R=outputs['pd_cam'][:, :3, :3], T=outputs['pd_cam'][:, :3, 3]
        )
        body_trans_verts = body_screen.clone()
        body_trans_verts[..., :2] = body_screen[..., :2] / 512.0 - 1.0

        # D. Body point sampling (uniform probabilities)
        body_faces = self.body_photo_renderer.faces.squeeze(0)
        num_body_faces = body_faces.shape[0]
        body_probabilities = torch.ones(num_body_faces)
        npoints, _ = mesh_based_mask_uniform_faces(
            body_trans_verts,
            flame_faces=body_faces,
            face_probabilities=body_probabilities,
            mask_ratio=self.cfg.PHOTOMETRIC.mask_ratio, IMAGE_SIZE=self.photo_image_size
        )

        # E. Sparse pixel transfer
        extra_points = transfer_pixels(gt_img, npoints, npoints)

        # F. Full-body mask (dataset precomputed: body+foot/face/both hands)
        fullbody_mask = batch['fullbody_mask'].to(gt_img.device)

        # G. Masking
        masked_img = masking(gt_img, fullbody_mask, extra_points, wr=self.cfg.PHOTOMETRIC.body_mask_dilation_radius, rendered_mask=rendered_mask)

        return gt_img, rendered_img, masked_img

    def _set_state(self,train=True):
        if train:
            self.backbone.train()
            self.head.train()
            self.face_generator.train()
        else:
            self.backbone.eval()
            self.head.eval()
            self.face_generator.eval()

    def run_fit(self):
        try:
            _tqdm_file = open('CONOUT$', 'w') if sys.platform == 'win32' else sys.stderr
        except OSError:
            _tqdm_file = sys.stderr
        self._set_state(train=True)
        writer = SummaryWriter(log_dir=self._writer_dir)
        os.makedirs(self._writer_dir, exist_ok=True)
        rank = dist.get_rank() if dist.is_initialized() else 0

        for epoch in range(1, self._total_epochs + 1):
            train_losses = {'total': 0.0, 'param_smplx': 0.0, 'param_flame': 0.0,
                      'hmr_2d': 0.0, 'hmr_3d': 0.0, 'dwpose_2d': 0.0,
                      'eye_closure': 0.0, 'lip_closure': 0.0, 'mouth_corner': 0.0,
                      'photometric_body': 0.0,
                      }
            n_batches = 0

            batch_bar = tqdm(self.train_dataloader, desc=f'Epoch {epoch}/{self._total_epochs}', leave=False, file=_tqdm_file)
            for batch in batch_bar:
                # 1. Main parts forward pass.
                img_patch = to_tensor(batch['ehm_image'], self.lightning_fabric.device)  # (B, C, H, W)
                outputs = self.forward_step(img_patch)

                pd_smplx_dict = self.ehm(outputs['body_param'], outputs['flame_param'],  pose_type='aa')

                pred_kps3d, mapping, _ = smplx_joints_to_dwpose(pd_smplx_dict['joints'])
                pred_kps2d   = self.cameras.perspective_projection(pred_kps3d, R = outputs['pd_cam'][:,:3,:3], T= outputs['pd_cam'][:,:3,3])

                kps2d_mask =  batch['dwpose_kp2d'][:,:,2] > 0.7
                loss_dwpose_2d = self.metric(pred_kps2d[..., :2][kps2d_mask] / 1024,  batch['dwpose_kp2d'][..., :2][kps2d_mask] ) * 0.01

                pred_norm = pred_kps2d[..., :2] / 1024
                face_pair_losses = self.face_pair_loss(pred_norm, batch['dwpose_kp2d'])
                loss_eye_closure = face_pair_losses['eye_closure'] * 10.0
                loss_lip_closure = face_pair_losses['lip_closure'] * 10.0
                loss_mouth_corner = face_pair_losses['mouth_corner'] * 10.0

                pred_smpl_3d = smplx2smpl_joints( pd_smplx_dict['vertices'],  self.smplx2smpl, self.smpl, self.J_regressor_extra, 'H36M-VAL-P2'  )
                pred_smpl_2d   = self.cameras.perspective_projection(pred_smpl_3d, R = outputs['pd_cam'][:,:3,:3], T= outputs['pd_cam'][:,:3,3])

                loss_smpl_2d = self.keypoint_2d_loss(pred_smpl_2d[...,:2] / 1024,   batch['smpl_kp2d'] ) * 0.01
                loss_smpl_3d = self.keypoint_3d_loss(pred_smpl_3d,  batch['smpl_kp3d'], pelvis_id=39 ) * 0.05

                loss_param_smplx = self.body_params_loss( outputs['body_param'],  batch['smplx_coeffs']  )
                loss_param_flame = self.head_params_loss( outputs['flame_param'], batch['flame_coeffs']  )

                # Photometric: prepare face + hand, single Generator forward
                pd_camera = GS_Camera(
                    **self.build_cameras_kwargs(pd_smplx_dict['vertices'].shape[0], 24),
                    R=outputs['pd_cam'][:, :3, :3], T=outputs['pd_cam'][:, :3, 3]
                )

                gt_img, body_rendered, body_masked = self.prepare_body_photometric(pd_smplx_dict, outputs, batch, pd_camera)

                gen_input = torch.cat([body_rendered, body_masked], dim=1)  # (B, 6, H, W)

                gen_output = self.face_generator(gen_input)  # (B, 3, H, W)
                B = gt_img.shape[0]
                recon_body = gen_output

                # Body photometric loss
                loss_photometric_body = self.photometric_loss(recon_body, gt_img) * 10.0

                body_rendered_img, body_masked_img, body_reconstructed_img = body_rendered, body_masked, recon_body
                body_gt_img = gt_img

                loss_main = loss_param_smplx + loss_param_flame + loss_smpl_3d + loss_smpl_2d + loss_dwpose_2d + loss_photometric_body + loss_eye_closure + loss_lip_closure + loss_mouth_corner

                # Backward pass.
                self.optimizer.zero_grad()
                self.generator_optimizer.zero_grad()
                self.lightning_fabric.backward(loss_main)
                #torch.nn.utils.clip_grad_norm_(self.face_generator.parameters(), 0.1)
                self.optimizer.step()
                self.generator_optimizer.step()

                # Accumulate losses for epoch-level logging.
                train_losses['total'] += loss_main.item()
                train_losses['param_smplx'] += loss_param_smplx.item()
                train_losses['param_flame'] += loss_param_flame.item()
                train_losses['hmr_2d'] += loss_smpl_2d.item()
                train_losses['hmr_3d'] += loss_smpl_3d.item()
                train_losses['dwpose_2d'] += loss_dwpose_2d.item()
                train_losses['eye_closure'] += loss_eye_closure.item()
                train_losses['lip_closure'] += loss_lip_closure.item()
                train_losses['mouth_corner'] += loss_mouth_corner.item()
                train_losses['photometric_body'] += loss_photometric_body.item()

                n_batches += 1

                # Update batch-level progress bar.
                avg = {k: v / max(n_batches, 1) for k, v in train_losses.items()}
                batch_bar.set_postfix(
                    loss=f"{avg['total']:.4f}", **{
                        '3D': f"{avg['hmr_3d']:.3f}", '2D': f"{avg['hmr_2d']:.3f}",
                        'dw2D': f"{avg['dwpose_2d']:.3f}", 'Params': f"{avg['param_smplx']+avg['param_flame']:.3f}"
                    }
                )

                # Visualization (uses last batch of the epoch).
                if epoch % self._visual_interval == 0 and rank == 0:
                    with torch.no_grad():
                        try:
                            self._visualize_train(batch, outputs, pd_smplx_dict, pred_kps2d, pred_smpl_2d,
                                                  (body_gt_img, body_rendered_img, body_masked_img, body_reconstructed_img),
                                                  epoch, rank)
                        except RuntimeError:
                            torch.cuda.empty_cache()

            # Save train loss for TensorBoard logging.
            train_loss_for_log = avg

            # Validation and checkpoint.
            val_avg = None
            with torch.no_grad():
                if epoch % self._val_interval == 0:
                    self._set_state(train=False)
                    val_avg = self.run_val(epoch, rank)
                    self._set_state(train=True)

                if epoch % self._save_interval == 0:
                    self.save_checkpoints(f'ehm_model_ep{epoch}.pt', epoch)

            # Tensorboard logging (train/val on same graph).
            for k, v in train_loss_for_log.items():
                if val_avg is not None and k in val_avg:
                    writer.add_scalars(f'loss_{k}', {'train': v, 'valid': val_avg[k]}, epoch)
                else:
                    writer.add_scalars(f'loss_{k}', {'train': v}, epoch)

            writer.add_scalar('lr', self.scheduler.get_last_lr()[0], epoch)
            writer.add_scalar('generator_lr', self.generator_scheduler.get_last_lr()[0], epoch)
            self.scheduler.step()
            self.generator_scheduler.step()

        writer.close()

        del self.optimizer, self.train_dataloader
        torch.cuda.empty_cache()

    # Fixed by SH Heo: changed iter_idx to epoch
    def save_checkpoints(self, name='latest.pt', epoch=1, optimizer=False):
        if self._debug:
            return
        saving_path = os.path.join(self._dump_dir, 'stage1_checkpoints')
        # remove old best model
        try:
            if name.startswith('best'):
                models = os.listdir(saving_path)
                for m in models:
                    if m.startswith('best'):
                        os.remove(os.path.join(saving_path, m))
        except:
            pass

        state = {'backbone': self.backbone, 'meta_cfg': self.cfg._dump, 'epoch': epoch,
                 'head':self.head,
                 'face_generator': self.face_generator
                 }
        if optimizer:
            state['optimizer'] = self.optimizer

        self.lightning_fabric.save(os.path.join(saving_path, name), state)
        print('Model saved at {}.'.format(os.path.join(saving_path, name)))

    # Fixed by SH Heo: changed cur_iter to epoch
    def run_val(self, epoch, rank):
        if len(self.val_dataloader.dataset) == 0:
            return {k: 0.0 for k in ['total', 'param_smplx', 'param_flame', 'hmr_2d', 'hmr_3d', 'dwpose_2d',
                                      'eye_closure', 'lip_closure', 'mouth_corner',
                                      'photometric_body',
                                      #'eyebrow_pair', 'eyebrow_eye_pair', 'eye_lip'
                                     ]}

        val_iter = iter(self.val_dataloader)

        sample_batches = 2
        val_batches = []

        for i, batch in enumerate(val_iter):
            if i >= sample_batches:
                break
            val_batches.append(batch)
        val_idx = 0

        val_losses = {'total': 0.0, 'param_smplx': 0.0, 'param_flame': 0.0,
                      'hmr_2d': 0.0, 'hmr_3d': 0.0, 'dwpose_2d': 0.0,
                      'eye_closure': 0.0, 'lip_closure': 0.0, 'mouth_corner': 0.0,
                      'photometric_body': 0.0,
                      }
        n_batches = 0

        for batch in val_batches:
            # 1. Main parts forward pass.
            # tmp_ori_pose = outputs['body_param']['global_pose'].clone()    tmp_body_pose = outputs['body_param']['body_pose'].clone()
            img_patch = to_tensor(batch['ehm_image'], self.lightning_fabric.device)  # (B, C, H, W)
            outputs = self.forward_step(img_patch)  # {...}

            pd_smplx_dict = self.ehm(outputs['body_param'], outputs['flame_param'],  pose_type='aa')

            # Compute validation losses.
            pred_kps3d_dw, mapping, _ = smplx_joints_to_dwpose(pd_smplx_dict['joints'])
            pred_kps2d_dw = self.cameras.perspective_projection(pred_kps3d_dw, R=outputs['pd_cam'][:,:3,:3], T=outputs['pd_cam'][:,:3,3])
            kps2d_mask = batch['dwpose_kp2d'][:,:,2] > 0.7
            loss_dwpose_2d = self.metric(pred_kps2d_dw[..., :2][kps2d_mask] / 1024, batch['dwpose_kp2d'][..., :2][kps2d_mask]) * 0.01

            pred_norm = pred_kps2d_dw[..., :2] / 1024
            gt_norm = batch['dwpose_kp2d'][..., :2]
            face_pair_losses = self.face_pair_loss(pred_norm, batch['dwpose_kp2d'])
            loss_eye_closure = face_pair_losses['eye_closure'] * 10.0
            loss_lip_closure = face_pair_losses['lip_closure'] * 10.0
            loss_mouth_corner = face_pair_losses['mouth_corner'] * 10.0

            pred_smpl_3d = smplx2smpl_joints(pd_smplx_dict['vertices'], self.smplx2smpl, self.smpl, self.J_regressor_extra, 'H36M-VAL-P2')
            pred_smpl_2d = self.cameras.perspective_projection(pred_smpl_3d, R=outputs['pd_cam'][:,:3,:3], T=outputs['pd_cam'][:,:3,3])
            loss_smpl_2d = self.keypoint_2d_loss(pred_smpl_2d[...,:2] / 1024, batch['smpl_kp2d']) * 0.01
            loss_smpl_3d = self.keypoint_3d_loss(pred_smpl_3d, batch['smpl_kp3d'], pelvis_id=39) * 0.05

            loss_param_smplx = self.body_params_loss(outputs['body_param'], batch['smplx_coeffs'])
            loss_param_flame = self.head_params_loss(outputs['flame_param'], batch['flame_coeffs'])

            # Body photometric loss (same path and weight as training)
            pd_camera = GS_Camera(
                **self.build_cameras_kwargs(pd_smplx_dict['vertices'].shape[0], 24),
                R=outputs['pd_cam'][:, :3, :3], T=outputs['pd_cam'][:, :3, 3]
            )
            gt_img, body_rendered, body_masked = self.prepare_body_photometric(pd_smplx_dict, outputs, batch, pd_camera)
            gen_input = torch.cat([body_rendered, body_masked], dim=1)  # (B, 6, H, W)
            gen_output = self.face_generator(gen_input)  # (B, 3, H, W)
            loss_photometric_body = self.photometric_loss(gen_output, gt_img) * 10.0

            loss_total = loss_param_smplx + loss_param_flame + loss_smpl_3d + loss_smpl_2d + loss_dwpose_2d + loss_photometric_body + loss_eye_closure + loss_lip_closure + loss_mouth_corner

            val_losses['total'] += loss_total.item()
            val_losses['param_smplx'] += loss_param_smplx.item()
            val_losses['param_flame'] += loss_param_flame.item()
            val_losses['hmr_2d'] += loss_smpl_2d.item()
            val_losses['hmr_3d'] += loss_smpl_3d.item()
            val_losses['dwpose_2d'] += loss_dwpose_2d.item()
            val_losses['eye_closure'] += loss_eye_closure.item()
            val_losses['lip_closure'] += loss_lip_closure.item()
            val_losses['mouth_corner'] += loss_mouth_corner.item()
            val_losses['photometric_body'] += loss_photometric_body.item()

            n_batches += 1

            pd_proj_joints   = self.cameras.perspective_projection(pd_smplx_dict['joints'], R = outputs['pd_cam'][:,:3,:3], T= outputs['pd_cam'][:,:3,3]) # [1,145,3]  55 + 68 + 22
            pred_kps2d = smplx_joints_to_dwpose(pd_proj_joints)[0]  # [1,145,3] -> [1,134,3]

            # visualization
            if epoch % self._visual_interval == 0 and rank == 0:
                try:
                    val_idx = self._visualize_val(batch, outputs, pd_smplx_dict, pred_kps2d, epoch, val_idx, rank)
                except RuntimeError:
                    torch.cuda.empty_cache()

        val_avg = {k: v / max(n_batches, 1) for k, v in val_losses.items()}
        return val_avg

    # ========== Internal Functions ==========
    def _params_main(self):
        return list(self.head.parameters()) + list(self.backbone.parameters())

    def _init_backbone(self):
        print(f'Loading backbone weights from {self.cfg.BACKBONE.backbone_ckpt}')
        state_dict = torch.load(self.cfg.BACKBONE.backbone_ckpt, map_location='cpu')['state_dict']
        state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items() if k.startswith('backbone.') and 'cls_token' not in k}  # Fixed by SH Heo: strip 'backbone.' prefix and exclude cls_token
        missing, unexpected = self.backbone.load_state_dict(state_dict)

    def _visualize_train(self, batch, outputs, pd_smplx_dict, pred_kps2d, pred_smpl_2d, body_photo_tensors, epoch, rank):
        body_gt_img, body_rendered_img, body_masked_img, body_reconstructed_img = body_photo_tensors
        batch_images = batch['image']
        n_imgs = len(batch_images)
        lights=PointLights(device=self.lightning_fabric.device, location=[[0.0, -1.0, -10.0]])
        img_indices = range(min(1, n_imgs))
        save_path = os.path.join(self._dump_dir ,"visual_train")
        os.makedirs(save_path,exist_ok=True)
        for im_idx in img_indices:
            _img = (np.clip(batch_images[im_idx].clone().cpu().numpy(),0,1)*255).transpose(1,2,0).astype(np.uint8)
            _img = cv2.resize(_img, (1024, 1024), interpolation=cv2.INTER_LINEAR)
            orig_img = _img

            if  batch['smpl_kp'][im_idx]:
                _t_lmk_dwp = (pred_smpl_2d[im_idx,:,:2]).detach().cpu().numpy()
                _landmark_dwp = batch['smpl_kp2d'][im_idx, ...].detach().cpu().numpy()
                _img = draw_landmarks(_landmark_dwp[:,:2] * 1024,  _img,  color=(0, 255, 0), viz_index = True )
                _img = draw_landmarks(_t_lmk_dwp,  _img,  color=(255, 0, 0),  viz_index = True )
            else:
                _t_lmk_dwp = (pred_kps2d[im_idx,:,:2]).detach().cpu().numpy()
                _landmark_dwp = batch['dwpose_kp2d'][im_idx, ...].detach().cpu().numpy()
                _img = draw_landmarks(_landmark_dwp * 1024 ,  _img,  color=(0, 255, 0), viz_index = True )
                _img = draw_landmarks(_t_lmk_dwp,  _img,  color=(255, 0, 0),  viz_index = True )

            pd_camera = GS_Camera(**self.build_cameras_kwargs(1,24), R = outputs['pd_cam'][im_idx:im_idx+1,:3,:3], T = outputs['pd_cam'][im_idx:im_idx+1,:3,3])
            pd_mesh_img = self.body_renderer.render_mesh(pd_smplx_dict['vertices'][None, im_idx,...], pd_camera, lights=lights)
            pd_mesh_img = (pd_mesh_img[:,:3].cpu().numpy()).clip(0, 255).astype(np.uint8)[0].transpose(1,2,0)
            pd_mesh_img = cv2.addWeighted( _img, 0.3, pd_mesh_img, 0.7, 0)

            _dwpose_img = orig_img.copy()
            _gt_dwpose = batch['dwpose_kp2d'][im_idx, :, :2].detach().cpu().numpy()
            _pd_dwpose = (pred_kps2d[im_idx, :, :2]).detach().cpu().numpy()
            _gt_dwpose_scaled = _gt_dwpose * 1024
            _dwpose_img = draw_landmarks(_gt_dwpose_scaled, _dwpose_img, color=(0, 255, 0), viz_index=True)
            _dwpose_img = draw_landmarks(_gt_dwpose_scaled[41:51], _dwpose_img, color=(0, 255, 255), viz_index=False)   # eyebrow
            _dwpose_img = draw_landmarks(_gt_dwpose_scaled[60:72], _dwpose_img, color=(255, 0, 0), viz_index=False)     # eye
            _dwpose_img = draw_landmarks(_gt_dwpose_scaled[72:84], _dwpose_img, color=(0, 165, 255), viz_index=False)   # outer lip
            _dwpose_img = draw_landmarks(_gt_dwpose_scaled[84:92], _dwpose_img, color=(255, 0, 255), viz_index=False)   # inner lip

            _img = np.concatenate((orig_img, _dwpose_img, pd_mesh_img), axis=1)
            _img = cv2.resize(_img, ( _img.shape[1] // 2, _img.shape[0] // 2 ), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(save_path,f"smplx_ep{epoch}_{im_idx}_{rank}.png"), cv2.cvtColor(_img.copy(), cv2.COLOR_RGB2BGR))

            # Photometric debug visualization (body)
            body_panels = []
            for tensor in [body_gt_img, body_rendered_img, body_masked_img, body_reconstructed_img]:
                panel = (tensor[im_idx].detach().cpu().numpy().transpose(1,2,0) * 255).clip(0,255).astype(np.uint8)
                body_panels.append(panel)
            body_photo_strip = np.concatenate(body_panels, axis=1)
            cv2.imwrite(os.path.join(save_path, f"photo_body_ep{epoch}_{im_idx}_{rank}.png"), cv2.cvtColor(body_photo_strip, cv2.COLOR_RGB2BGR))

    def _visualize_val(self, batch, outputs, pd_smplx_dict, pred_kps2d, epoch, val_idx, rank):
        batch_images = batch['image']

        n_imgs = len(batch_images)
        lights=PointLights(device=self.lightning_fabric.device, location=[[0.0, -1.0, -10.0]])
        img_indices = range(min(1, n_imgs))
        save_path = os.path.join(self._dump_dir , "visual_val")
        os.makedirs(save_path,exist_ok=True)

        for im_idx in img_indices:
            _img = (np.clip(batch_images[im_idx].clone().cpu().numpy(),0,1)*255).transpose(1,2,0).astype(np.uint8)
            _img = cv2.resize(_img, (1024, 1024), interpolation=cv2.INTER_LINEAR)

            _t_lmk_dwp = pred_kps2d[im_idx,:,:2].detach().cpu().numpy()

            if  batch['smpl_kp'][im_idx]:
                _t_lmk_dwp = (pred_kps2d[im_idx,:,:2]).detach().cpu().numpy()
                _landmark_dwp = batch['smpl_kp2d'][im_idx, ...].detach().cpu().numpy()
                _img = draw_landmarks(_landmark_dwp[:,:2] * 1024,  _img,  color=(0, 255, 0), viz_index = False ) # green
                _img = draw_landmarks(_t_lmk_dwp,  _img,  color=(255, 0, 0),  viz_index = True ) # red
            else:
                _t_lmk_dwp = (pred_kps2d[im_idx,:,:2]).detach().cpu().numpy()
                _landmark_dwp = batch['dwpose_kp2d'][im_idx, ...].detach().cpu().numpy()
                _img = draw_landmarks(_landmark_dwp * 1024 ,  _img,  color=(0, 255, 0), viz_index = False ) # green
                _img = draw_landmarks(_t_lmk_dwp,  _img,  color=(255, 0, 0),  viz_index = True ) # red

            _img = draw_landmarks(_landmark_dwp,  _img,  color=(0, 255, 0), viz_index = True) # green
            _img = draw_landmarks(_t_lmk_dwp,  _img,  color=(255, 0, 0), viz_index = True ) # red

            pd_camera = GS_Camera(**self.build_cameras_kwargs(1,24), R = outputs['pd_cam'][im_idx:im_idx+1,:3,:3], T = outputs['pd_cam'][im_idx:im_idx+1,:3,3])
            pd_mesh_img = self.body_renderer.render_mesh(pd_smplx_dict['vertices'][None, im_idx,...], pd_camera, lights=lights)
            pd_mesh_img = (pd_mesh_img[:,:3].detach().cpu().numpy()).clip(0, 255).astype(np.uint8)[0].transpose(1,2,0)
            pd_mesh_img = cv2.addWeighted( _img, 0.3, pd_mesh_img, 0.7, 0)

            _img = np.concatenate((_img, pd_mesh_img), axis=1)
            _img = cv2.resize(_img, ( _img.shape[1] // 2, _img.shape[0] // 2 ), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(save_path,f"val_ep{epoch}_{val_idx}_{rank}.png"), cv2.cvtColor(_img.copy(), cv2.COLOR_RGB2BGR))

            val_idx += 1

        return val_idx
