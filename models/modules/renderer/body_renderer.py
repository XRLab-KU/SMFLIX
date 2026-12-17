import torch
import os.path as osp
from pytorch3d.io import load_obj
from .base_renderer import BaseMeshRenderer
from utils.helper import face_vertices
from utils.graphics import GS_BaseMeshRenderer
from utils.graphics import GS_BaseMeshRenderer as GS_BaseMeshRenderer_Photo

import numpy as np
from pytorch3d.renderer import ( RasterizationSettings, PointLights, MeshRenderer,
                                MeshRasterizer, TexturesVertex, TexturesUV, SoftPhongShader,
                                look_at_view_transform, BlendParams, OrthographicCameras, AmbientLights)
from utils.graphics_utils import GS_MeshRasterizer
from pytorch3d.structures import Meshes
from torch import nn
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
class Renderer(BaseMeshRenderer):
    ''' visualizer
    '''

    def __init__(self, assets_dir, image_size=1024, device='cuda', focal_length=12):
        super().__init__(assets_dir, image_size, device, focal_length=focal_length)
        topology_path = osp.join(assets_dir, 'smplx_tex.obj')
        self.focal_length=focal_length
        verts, faces, aux = load_obj(topology_path)
        uvcoords = aux.verts_uvs[None, ...]      # (N, V, 2)
        uvfaces = faces.textures_idx[None, ...]  # (N, F, 3)
        faces = faces.verts_idx[None, ...]
        self.register_buffer('faces', faces)
        self.register_buffer('raw_uvcoords', uvcoords)

        # uv coords
        uvcoords = torch.cat(
            [uvcoords, uvcoords[:, :, 0:1]*0.+1.], -1)  # [bz, ntv, 3]
        uvcoords = uvcoords*2 - 1
        uvcoords[..., 1] = -uvcoords[..., 1]
        face_uvcoords = face_vertices(uvcoords, uvfaces)
        self.register_buffer('uvcoords', uvcoords)
        self.register_buffer('uvfaces', uvfaces)
        self.register_buffer('face_uvcoords', face_uvcoords)

        self.setup()
    def setup(self):
        raster_settings = RasterizationSettings(
            image_size=self.image_size,
            faces_per_pixel=1,
            cull_backfaces=True,
            perspective_correct=True
        )

        self.lights = PointLights(
            device=self.device,
            location=((0.0, 0.0, 5.0), ),
            ambient_color=((0.5, 0.5, 0.5), ),
            diffuse_color=((0.5, 0.5, 0.5), ),
            specular_color=((0.01, 0.01, 0.01), )
        )

        self.mesh_rasterizer = MeshRasterizer(raster_settings=raster_settings)
        self.debug_renderer = MeshRenderer(
            rasterizer=self.mesh_rasterizer,
            shader=SoftPhongShader(device=self.device, lights=self.lights)
        )

        R, T = look_at_view_transform(dist=10)
        self.principal_point = nn.Parameter(torch.zeros(1, 2).float().to(self.device))
        self.R = nn.Parameter(matrix_to_rotation_6d(R).to(self.device))
        self.t = nn.Parameter(T.to(self.device))

        self.debug_renderer.rasterizer.raster_settings.image_size = self.image_size

        self.cameras = OrthographicCameras(device=self.device, focal_length=1, R=rotation_6d_to_matrix(self.R), T=self.t,)

    def render_image(self, transformed_vertices, skin_color=[252, 224, 203], bg_color=[50, 50, 50]):   # (RGB) boy skin color: [252, 224, 203], girl skin color:  [254, 242, 240]
        B = transformed_vertices.shape[0]
      
        faces = self.faces.repeat(B, 1, 1)

        V = transformed_vertices.shape[1]

        points = transformed_vertices.clone()

        ## rasterizer near 0 far 100. move mesh so minz larger than 0
        points[:, :, 1:] = -points[:, :, 1:]

        if isinstance(skin_color, (list, tuple)):
            verts_rgb = torch.from_numpy(np.array(skin_color)/255.).cuda().float()[None, None, :].repeat(B, V, 1)
        else:
            verts_rgb = torch.from_numpy(skin_color).cuda().float()

        textures = TexturesVertex(verts_features=verts_rgb.cuda())
        meshes_world = Meshes(verts=[points[i] for i in range(B)], faces=[faces[i] for i in range(B)], textures=textures)

        blend = BlendParams(background_color=np.array(bg_color)/225.)

        fragments = self.mesh_rasterizer(meshes_world, cameras=self.cameras)
        rendering = self.debug_renderer.shader(fragments, meshes_world, cameras=self.cameras, blend_params=blend)

        return {'rendered_img': rendering[..., :3]}

    def forward(self, vertices, faces=None, landmarks={}, cameras=None, transform_matrix=None, focal_length=None, is_weak_cam=False, ret_image=True):
        if faces is None:
            faces = self.faces.squeeze(0)
        return super().forward(vertices, faces, landmarks, cameras, transform_matrix, focal_length, is_weak_cam, ret_image)
    
    
class Renderer2(GS_BaseMeshRenderer):
    def __init__(self, assets_dir, image_size=1024, device='cuda', focal_length=24):
        super().__init__( image_size, focal_length=focal_length,inverse_light=True)
        topology_path = osp.join(assets_dir, 'smplx_tex.obj')
        self.focal_length=focal_length
        verts, faces, aux = load_obj(topology_path)
        uvcoords = aux.verts_uvs[None, ...]      # (N, V, 2)
        uvfaces = faces.textures_idx[None, ...]  # (N, F, 3)
        faces = faces.verts_idx[None, ...]
        self.register_buffer('faces', faces)
        self.register_buffer('raw_uvcoords', uvcoords)

        # uv coords
        uvcoords = torch.cat(
            [uvcoords, uvcoords[:, :, 0:1]*0.+1.], -1)  # [bz, ntv, 3]
        uvcoords = uvcoords*2 - 1
        uvcoords[..., 1] = -uvcoords[..., 1]
        face_uvcoords = face_vertices(uvcoords, uvfaces)
        self.register_buffer('uvcoords', uvcoords)
        self.register_buffer('uvfaces', uvfaces)
        self.register_buffer('face_uvcoords', face_uvcoords)
        
    def render_textured_mesh(self, vertices, uvmap, cameras=None, lights=None, verts_uvs=None, faces_uvs=None):
        device = vertices.device
        B, V = vertices.shape[:2]

        faces = self.faces

        if verts_uvs is None or faces_uvs is None:
            # fallback: use OBJ UV from smplx_tex.obj (already includes teeth if setup_renderer_teeth was called)
            faces_uvs = self.uvfaces.squeeze(0)       # [F, 3]
            verts_uvs = self.raw_uvcoords.squeeze(0).clone()  # [V_uv, 2]
        elif hasattr(self, '_teeth_texcoords'):
            # External UV provided but missing teeth — append teeth UV
            num_uv_ext = verts_uvs.shape[0]
            verts_uvs = torch.cat([verts_uvs, self._teeth_texcoords.to(verts_uvs.device)], dim=0)
            faces_uvs = torch.cat([faces_uvs, (self._teeth_faces_uv_idx + num_uv_ext).to(faces_uvs.device)], dim=0)

        t_faces = faces.repeat(B, 1, 1)
        t_faces_uvs = faces_uvs[None].repeat(B, 1, 1)
        t_verts_uvs = verts_uvs[None].repeat(B, 1, 1)

        textures = TexturesUV(maps=uvmap, faces_uvs=t_faces_uvs, verts_uvs=t_verts_uvs)
        mesh = Meshes(
            verts=vertices.to(device),
            faces=t_faces.to(device),
            textures=textures
        )

        if lights is None:
            lights = self.lights
        renderer = MeshRenderer(
            rasterizer=GS_MeshRasterizer(cameras=cameras, raster_settings=self.raster_settings),
            shader=SoftPhongShader(cameras=cameras, lights=lights.to(device), device=device, blend_params=self.blend)
        )

        render_results = renderer(mesh).permute(0, 3, 1, 2)
        images = render_results[:, :3]
        alpha_images = render_results[:, 3:]
        alpha = alpha_images.expand(-1, 3, -1, -1) < 0.5
        images[alpha] = 0.0
        images = torch.cat([images, 1 - alpha[:, :1] * 1.0], dim=1)
        images = images * 255

        return images

    def forward(self, vertices, faces=None, landmarks={}, cameras=None, transform_matrix=None, focal_length=None, is_weak_cam=False, ret_image=True):
        if faces is None:
            faces = self.faces.squeeze(0)
        return super().forward(vertices, faces, landmarks, cameras, transform_matrix, focal_length, ret_image)