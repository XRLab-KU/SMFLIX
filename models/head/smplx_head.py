import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from omegaconf import OmegaConf
from .pose_transformer import TransformerDecoder


def get_proj_matrix( tanfov,device, z_near=0.01, z_far=100, z_sign=1.0,):

    tanHalfFovY = tanfov
    tanHalfFovX = tanfov

    top = tanHalfFovY * z_near
    bottom = -top
    right = tanHalfFovX * z_near
    left = -right
    z_sign = 1.0

    proj_matrix = torch.zeros(4, 4).float().to("cuda")
    proj_matrix[0, 0] = 2.0 * z_near / (right - left)
    proj_matrix[1, 1] = 2.0 * z_near / (top - bottom)
    proj_matrix[0, 2] = (right + left) / (right - left)
    proj_matrix[1, 2] = (top + bottom) / (top - bottom)
    proj_matrix[3, 2] = z_sign
    proj_matrix[2, 2] = z_sign * z_far / (z_far - z_near)
    proj_matrix[2, 3] = -(z_far * z_near) / (z_far - z_near)
    return proj_matrix


class SMPLXTransformerDecoderHead(nn.Module):
    """ 
    Cross-attention based SKEL Transformer decoder
    """

    def __init__(self, cfg, batch_size):
        super().__init__()
        self.cfg = cfg

        self.num_betas = 10
        self.input_is_mean_shape = False
        n_cam = 3

        # Shared transformer args
        transformer_args = {
                'num_tokens' : 1,
                'token_dim'  : 1,
                'dim'        : 1024,
            }
        transformer_args.update(OmegaConf.to_container(self.cfg, resolve=True))  # type: ignore
        dim = transformer_args['dim']

        self.body_hand_transformer = TransformerDecoder(**transformer_args)

        # Body decoder: global_pose(6) + body_pose(126) + shape(200) + cam(3)
        self.body_pose_decoder = nn.Linear(dim, 132)      # global(6) + body(126) = 22 * 6D
        self.smplx_shape_decoder = nn.Linear(dim, 200)
        self.cam_decoder = nn.Linear(dim, n_cam)
        # Hand decoder: left_hand(90) + right_hand(90)
        self.hand_pose_decoder = nn.Linear(dim, 180)      # (15 + 15) * 6D

        # Face decoder: jaw(3) + eyelid(2) + expression(50) + flame_shape(300)
        self.face_transformer = TransformerDecoder(**transformer_args)
        self.flame_poses_decoder = nn.Linear(dim, 14)
        self.flame_shape_decoder = nn.Linear(dim, 300)
        self.flame_expression_decoder = nn.Linear(dim, 50)
        # Load mean shape parameters as initial values.
        # from lib.modeling.smplx_model.smpl_layer import SMPL_Layer
        # SMPL Layers
        person_center='head'
        self.nrot = 53
        # self.focal = 24
        self.proj_mats  = None
        self.focal_length = torch.tensor([24])
        self.z_near=0.01
        self.z_far=100

        if self.focal_length.ndim == 1:  # (N,)
            self.focal_length = self.focal_length[:, None]  # (N, 1)
        self.focal_length = self.focal_length.expand(batch_size, 2)  # (N, 2)
        self.set_smpl_init()

    def set_smpl_init(self):
        init_body_pose = torch.eye(3).reshape(1,3,3).repeat(self.nrot,1,1)[:,:,:2].flatten(1).reshape(1, -1)
        init_betas = torch.zeros(1, self.num_betas)
        init_betas_kid = torch.zeros(1, self.num_betas + 1)
        init_cam = torch.zeros(1, 3)
        init_expression = torch.zeros(1, self.num_betas)

        self.register_buffer('init_body_pose', init_body_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_betas_kid', init_betas_kid)
        self.register_buffer('init_cam', init_cam)
        self.register_buffer('init_expression', init_expression)

    def get_projection_transform(self, batch_size=2, device="CUDA"):
        if self.proj_mats is None:
            proj_mats=[]
            if  torch.unique(self.focal_length).numel()==1: # True
                invtanfov=self.focal_length[0,0]  #
                proj_mat=get_proj_matrix(1/invtanfov,device,z_near=self.z_near,z_far=self.z_far)
                proj_mats=proj_mat[None].repeat(self.focal_length.shape[0],1,1)
            else:
                for invtanfov in self.focal_length:
                    invtanfov=invtanfov[0]; assert invtanfov[0]==invtanfov[1]
                    proj_mat=get_proj_matrix(1/invtanfov,device,z_near=self.z_near,z_far=self.z_far)
                    proj_mats.append(proj_mat[None])
                proj_mats=torch.cat(proj_mats,dim=0)
            self.proj_mats=proj_mats
        else:
            proj_mats=self.proj_mats
        return proj_mats

    def get_full_proj(self, pd_cam):
        B = pd_cam.shape[0]

        T = pd_cam # [B,1,3]
        R = torch.tensor([
                [-1.0,  0.0,  0.0],
                [ 0.0, -1.0,  0.0],
                [ 0.0,  0.0,  1.0]
            ], device=pd_cam.device, dtype=pd_cam.dtype).unsqueeze(0).expand(B, -1, -1)

        Tmat=torch.eye(4,device=R.device)[None].repeat(R.shape[0],1,1)
        Tmat[:,:3,:3] = R.clone()
        Tmat[:,:3,3] = T.clone()
        return Tmat
    
    def rot6d_to_rotmat(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert 6D rotation representation to 3x3 rotation matrix.
        Args:
            x: (B, N, 6) 6D representation
        Returns:
            (B, N, 3, 3): rotation matrices
        """
        B, N = x.shape[:2]
        x = x.view(B, N, 2, 3)  # (B, N, 2, 3)

        a1 = x[:, :, 0]  # (B, N, 3)
        a2 = x[:, :, 1]  # (B, N, 3)

        b1 = F.normalize(a1, dim=-1)  # (B, N, 3)
        dot = torch.einsum('bij,bij->bi', b1, a2).unsqueeze(-1)  # (B, N, 1)
        b2 = F.normalize(a2 - dot * b1, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)

        rotmat = torch.stack([b1, b2, b3], dim=-1)  # (B, N, 3, 3)
        return rotmat

    def forward(self, x, **kwargs):
        B = x.shape[0]
        # vit pretrained backbone is channel-first. Change to token-first
        x = einops.rearrange(x, 'b c h w -> b (h w) c')

        # Input token to transformer is zero token.
        token = x.new_zeros(B, 1, 1)

        # Pass through 2 decoders with shared context
        body_hand_token = self.body_hand_transformer(token, context=x).squeeze(1)   # (B, dim)
        face_token = self.face_transformer(token, context=x).squeeze(1)   # (B, dim)

        # Body decoder: global_pose + body_pose + shape + cam
        body_param_dict = {}
        body_pose = self.body_pose_decoder(body_hand_token)                    # (B, 132)
        body_pose += self.init_body_pose[:,:132]
        body_param_dict['global_pose'] = self.rot6d_to_rotmat( body_pose[:,:6].unsqueeze(1).reshape((-1,1,6)) )
        body_param_dict['body_pose'] =  self.rot6d_to_rotmat( body_pose[:,6:132].unsqueeze(1).reshape((-1,21,6)) )
        body_param_dict['shape'] = self.smplx_shape_decoder(body_hand_token)

        # Hand decoder: left_hand + right_hand
        hand_pose = self.hand_pose_decoder(body_hand_token)                    # (B, 180)
        body_param_dict['left_hand_pose'] = self.rot6d_to_rotmat( hand_pose[:,:90].unsqueeze(1).reshape((-1,15,6)) )
        body_param_dict['right_hand_pose'] = self.rot6d_to_rotmat( hand_pose[:,90:180].unsqueeze(1).reshape((-1,15,6)) )

        body_param_dict['eye_pose'] = None
        body_param_dict['jaw_pose'] = None
        body_param_dict['joints_offset'] = None

        # Face decoder: jaw + eyelid + expression + flame_shape
        flame_param_dict = {}
        flame_pose = self.flame_poses_decoder(face_token)
        # flame_param_dict['eye_pose_params'] = flame_pose[:,:6]
        # flame_param_dict['pose_params'] = flame_pose[:,6:9]
        flame_param_dict['jaw_params'] = flame_pose[:,9:12]
        flame_param_dict['eyelid_params'] = flame_pose[:,12:14]
        flame_param_dict['expression_params'] = self.flame_expression_decoder(face_token)
        flame_param_dict['shape_params'] = self.flame_shape_decoder(face_token)

        # Camera (from body decoder)
        bias = torch.tensor([ 0, 0, 1.5], device=body_hand_token.device)
        pd_cam = self.cam_decoder(body_hand_token)
        pd_cam += bias
        pd_cam[:, 2:] =  24 /  (pd_cam[:, 2:] +  1e-9) # f / s

        RT= self.get_full_proj(pd_cam) # [B,9]

        all_out =  {}
        all_out['pd_cam'] = RT  # [4,4]
        all_out['body_param'] = body_param_dict
        all_out['flame_param'] = flame_param_dict

        return all_out






