import os
import cv2
import torch
import OpenGL
OpenGL.ERROR_CHECKING = False   # skip per-GL-call glCheckError in the render loop
import pyrender
import trimesh
import numpy as np
from PIL import Image
from pytorch3d.transforms import matrix_to_axis_angle

# OpenCV -> pyrender's OpenGL
MESH_AXIS_FLIP = np.array([1.0, -1.0, -1.0], dtype=np.float32)
MESH_FOCAL = 24.0


def sanitize_bbox(bbox, img_width, img_height):
    x, y, w, h = bbox
    x1 = np.max((0, x))
    y1 = np.max((0, y))
    x2 = np.min((img_width - 1, x1 + np.max((0, w - 1))))
    y2 = np.min((img_height - 1, y1 + np.max((0, h - 1))))
    if w * h > 0 and x2 > x1 and y2 > y1:
        bbox = np.array([x1, y1, x2 - x1, y2 - y1])
    else:
        bbox = None
    return bbox


def process_bbox(bbox, img_width, img_height, input_img_shape, ratio=1.25):
    bbox = sanitize_bbox(bbox, img_width, img_height)
    if bbox is None:
        return bbox
    w = bbox[2]
    h = bbox[3]
    c_x = bbox[0] + w / 2.
    c_y = bbox[1] + h / 2.
    aspect_ratio = input_img_shape[1] / input_img_shape[0]
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    bbox[2] = w * ratio
    bbox[3] = h * ratio
    bbox[0] = c_x - bbox[2] / 2.
    bbox[1] = c_y - bbox[3] / 2.
    bbox = bbox.astype(np.float32)
    return bbox


def rotate_2d(pt_2d, rot_rad):
    x = pt_2d[0]
    y = pt_2d[1]
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    xx = x * cs - y * sn
    yy = x * sn + y * cs
    return np.array([xx, yy], dtype=np.float32)


def gen_trans_from_patch_cv(c_x, c_y, src_width, src_height, dst_width, dst_height, scale, rot, inv=False):
    src_w = src_width * scale
    src_h = src_height * scale
    src_center = np.array([c_x, c_y], dtype=np.float32)
    rot_rad = np.pi * rot / 180
    src_downdir = rotate_2d(np.array([0, src_h * 0.5], dtype=np.float32), rot_rad)
    src_rightdir = rotate_2d(np.array([src_w * 0.5, 0], dtype=np.float32), rot_rad)
    dst_w = dst_width
    dst_h = dst_height
    dst_center = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    dst_downdir = np.array([0, dst_h * 0.5], dtype=np.float32)
    dst_rightdir = np.array([dst_w * 0.5, 0], dtype=np.float32)
    src = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = src_center
    src[1, :] = src_center + src_downdir
    src[2, :] = src_center + src_rightdir
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0, :] = dst_center
    dst[1, :] = dst_center + dst_downdir
    dst[2, :] = dst_center + dst_rightdir
    if inv:
        trans = cv2.getAffineTransform(np.float32(dst), np.float32(src))
    else:
        trans = cv2.getAffineTransform(np.float32(src), np.float32(dst))
    trans = trans.astype(np.float32)
    return trans


def generate_patch_image(cvimg, bbox, scale, rot, do_flip, out_shape):
    img = cvimg.copy()
    img_height, img_width, img_channels = img.shape
    bb_c_x = float(bbox[0] + 0.5 * bbox[2])
    bb_c_y = float(bbox[1] + 0.5 * bbox[3])
    bb_width = float(bbox[2])
    bb_height = float(bbox[3])
    if do_flip:
        img = img[:, ::-1, :]
        bb_c_x = img_width - bb_c_x - 1
    trans = gen_trans_from_patch_cv(bb_c_x, bb_c_y, bb_width, bb_height, out_shape[1], out_shape[0], scale, rot)
    img_patch = cv2.warpAffine(img, trans, (int(out_shape[1]), int(out_shape[0])), flags=cv2.INTER_LINEAR)
    img_patch = img_patch.astype(np.float32)
    inv_trans = gen_trans_from_patch_cv(bb_c_x, bb_c_y, bb_width, bb_height, out_shape[1], out_shape[0], scale, rot,
                                        inv=True)
    return img_patch, trans, inv_trans


def extract_annotation(outputs, bbox):
    """Extract annotation dict from model outputs for JSON saving.

    Outer wrapper follows PEAR-base; smplx_params/flame_params follow test.py
    (flat axis-angle arrays; keys root_pose/lhand_pose/rhand_pose/shape/cam_trans).

    Expects pd_cam already folded to [I | tvec] in OpenCV cam space by the caller, so
    cam_trans comes out usable as `vertices + cam_trans`. That deviates from PEAR-base:
    render.py in SMPLFX_Evaluation expects a raw cam_trans and applies the head's fixed
    camera rotation itself, so it would double-apply it and misplace the mesh.
    """
    body_param = outputs['body_param']
    flame_param = outputs['flame_param']
    pd_cam = outputs['pd_cam']

    # Rotation matrix -> axis-angle, flattened to 1D
    root_aa  = matrix_to_axis_angle(body_param['global_pose'][0]).reshape(-1).cpu().tolist()      # (3,)
    body_aa  = matrix_to_axis_angle(body_param['body_pose'][0]).reshape(-1).cpu().tolist()        # (63,)
    lhand_aa = matrix_to_axis_angle(body_param['left_hand_pose'][0]).reshape(-1).cpu().tolist()   # (45,)
    rhand_aa = matrix_to_axis_angle(body_param['right_hand_pose'][0]).reshape(-1).cpu().tolist()  # (45,)

    annotation = {
        'bbox': [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
        'focal': [24.0, 24.0],
        'princpt': [0.0, 0.0],
        'smplx_params': {
            'root_pose':  root_aa,
            'body_pose':  body_aa,
            'lhand_pose': lhand_aa,
            'rhand_pose': rhand_aa,
            'shape':      body_param['shape'][0].cpu().tolist(),
            'cam_trans':  pd_cam[0, :3, 3].cpu().tolist(),
        },
        'flame_params': {
            'jaw_params':        flame_param['jaw_params'][0].cpu().tolist(),
            'eyelid_params':     flame_param['eyelid_params'][0].cpu().tolist(),
            'expression_params': flame_param['expression_params'][0].cpu().tolist(),
            'shape_params':      flame_param['shape_params'][0].cpu().tolist(),
        },
    }
    return annotation


def annotation_to_params(annotation, device):
    """Rebuild SMPLXF's inputs from an annotation -- the inverse of extract_annotation.

    Poses come back as axis-angle rather than the rotation matrices the head emitted.
    SMPLXF branches on global_pose.ndim, so [B, J, 3] takes its axis-angle path.
    """
    smplx_params, flame_params = annotation['smplx_params'], annotation['flame_params']

    def as_tensor(values, shape):
        return torch.tensor(values, dtype=torch.float32, device=device).reshape(shape)

    body_param = {
        'shape':           as_tensor(smplx_params['shape'], (1, -1)),
        'global_pose':     as_tensor(smplx_params['root_pose'], (1, 1, 3)),
        'body_pose':       as_tensor(smplx_params['body_pose'], (1, 21, 3)),
        'left_hand_pose':  as_tensor(smplx_params['lhand_pose'], (1, 15, 3)),
        'right_hand_pose': as_tensor(smplx_params['rhand_pose'], (1, 15, 3)),
    }
    flame_param = {
        'jaw_params':        as_tensor(flame_params['jaw_params'], (1, 3)),
        'eyelid_params':     as_tensor(flame_params['eyelid_params'], (1, 2)),
        'expression_params': as_tensor(flame_params['expression_params'], (1, -1)),
        'shape_params':      as_tensor(flame_params['shape_params'], (1, -1)),
    }
    return body_param, flame_param


def load_texture(texture_path, uv_path, faces):
    assert os.path.exists(texture_path), f'Texture not found: {texture_path}'
    assert os.path.exists(uv_path), f'UV not found: {uv_path}'
    texture_image = Image.open(texture_path).convert('RGB')
    per_vertex_uv = np.load(uv_path)['uv_coordinates']          # [F*3, 2]
    unweld_indices = faces.astype(np.int32).reshape(-1)         # [F*3]
    assert len(per_vertex_uv) == len(unweld_indices), (
        f'UV/face mismatch: {uv_path} has {len(per_vertex_uv)} uv coords but the mesh '
        f'has {len(faces)} faces ({len(unweld_indices)} corners). Teeth UVs missing?')
    print(f"Texture loaded: {texture_path} ({texture_image.size})")
    print(f"UV loaded: {uv_path} ({per_vertex_uv.shape})")
    return {
        'texture_image': texture_image,
        'per_vertex_uv': per_vertex_uv,
        'unweld_indices': unweld_indices,
        'faces_uv': np.arange(len(unweld_indices), dtype=np.int32).reshape(-1, 3),
        'faces': faces,
    }


def build_mesh_render_scene(tex):
    """Build the persistent pyrender scene and its single renderer.

    Exactly one renderer, resized per input by the caller: a Texture stores its GL id
    on itself, so a second renderer (= second GL context) re-uploading the shared
    texture raises "Texture already loaded into OpenGL context".

    The renderer is created here rather than by the caller so that OpenGL.ERROR_CHECKING
    (set at the top of this module) always lands before pyrender pulls in any OpenGL.*
    module -- PyOpenGL freezes that flag on the first OpenGL.* import (_configflags.py).
    """
    texture = pyrender.Texture(source=tex['texture_image'], source_channels='RGB')
    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.2, roughnessFactor=0.7, alphaMode='OPAQUE',
        baseColorTexture=texture,
    )
    scene = pyrender.Scene(ambient_light=(0.3, 0.3, 0.3))
    camera = pyrender.IntrinsicsCamera(fx=1.0, fy=1.0, cx=0.0, cy=0.0)
    scene.add(camera)
    for offset in ([0, -1, 1], [0, 1, 1], [1, 1, 2]):
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=0.8)
        light_pose = np.eye(4)
        light_pose[:3, 3] = np.array(offset, dtype=np.float32)
        scene.add(light, pose=light_pose)
    renderer = pyrender.OffscreenRenderer(viewport_width=1, viewport_height=1, point_size=1.0)
    return {'scene': scene, 'material': material, 'camera': camera, 'mesh_node': None,
            'renderer': renderer}


def render_mesh(vertices_cam, tex, cam_param, renderer, render_scene):
    """Render the textured mesh alone, against a blank background.

    Args:
        vertices_cam: [V, 3] OpenCV camera-space verts (verts + tvec)
        tex:          dict from load_texture
        cam_param:    dict with fx, fy, cx, cy (pixel intrinsics on the target image)
        renderer:     pyrender.OffscreenRenderer sized to the target image
        render_scene: dict from build_mesh_render_scene
    Returns:
        rgb:  [H, W, 3] uint8 BGR mesh render
        mask: [H, W] bool, True where the mesh covers a pixel
    """
    v_render = vertices_cam * MESH_AXIS_FLIP
    unweld = tex['unweld_indices']

    welded = trimesh.Trimesh(vertices=v_render, faces=tex['faces'], process=False)

    primitive = pyrender.Primitive(
        positions=v_render[unweld].astype(np.float32),
        normals=welded.vertex_normals[unweld].astype(np.float32),
        texcoord_0=tex['per_vertex_uv'],
        indices=tex['faces_uv'],
        material=render_scene['material'],
        mode=pyrender.GLTF.TRIANGLES,
    )
    py_mesh = pyrender.Mesh([primitive])

    scene = render_scene['scene']
    if render_scene['mesh_node'] is not None:
        scene.remove_node(render_scene['mesh_node'])
    render_scene['mesh_node'] = scene.add(py_mesh, 'mesh')

    camera = render_scene['camera']
    camera.fx, camera.fy = cam_param['fx'], cam_param['fy']
    camera.cx, camera.cy = cam_param['cx'], cam_param['cy']

    flags = pyrender.RenderFlags.RGBA | pyrender.RenderFlags.SKIP_CULL_FACES
    rgb, depth = renderer.render(scene, flags=flags)
    rgb = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
    mask = depth > 0
    return rgb, mask
