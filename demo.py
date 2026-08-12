from models.modules.smflix import SMFLIX
from models.pipeline.smflixnet import SMFLIXNet
import os
import json
import time
import uuid
import contextvars
from concurrent.futures import ThreadPoolExecutor
import torch
import cv2
import argparse
import numpy as np
import imageio
import gradio as gr
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
import torchvision.transforms as transforms
from ultralytics import YOLO
import lightning
from utils.general_utils import (
    ConfigDict, device_parser, add_extra_cfgs
)
from utils.demo_utils import (
    MESH_FOCAL, process_bbox, generate_patch_image, extract_annotation,
    annotation_to_params,
    load_texture, build_mesh_render_scene, render_mesh,
)
from tqdm import tqdm

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mkv', '.webm', '.mov'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def collect_inputs(input):
    """List the video/image files to process (a lone file path passes through).

    Deliberately outside Demo: callers run this first so an empty directory bails
    out without paying for the model load and the 4096x4096 texture upload.
    """
    if not os.path.isdir(input):
        return [input]
    return sorted(
        os.path.join(input, f) for f in os.listdir(input)
        if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
    )


class Demo:
    """Loads the model, detector and texture once, then renders any number of inputs.

    Holds the one pyrender renderer, so callers must close() when done.
    """

    def __init__(self, config_name, devices, model_path, texture_path, uv_path):
        meta_cfg = ConfigDict(
            model_config_path=os.path.join('configs', f'{config_name}.yaml')
        )
        meta_cfg = add_extra_cfgs(meta_cfg)
        lightning.fabric.seed_everything(10)

        torch.set_float32_matmul_precision('high')
        target_devices = device_parser(devices)
        self.device = torch.device(f'cuda:{target_devices[0]}')
        print(str(meta_cfg))

        self.smflixnet = SMFLIXNet(meta_cfg)
        _state = torch.load(model_path, map_location='cpu', weights_only=True)
        print(f"Model loaded from {model_path}")
        self.smflixnet.backbone.load_state_dict(_state['backbone'], strict=False)
        self.smflixnet.head.load_state_dict(_state['head'], strict=False)
        self.smflixnet = self.smflixnet.eval().to(self.device)  # check .eval()

        self.smflix = SMFLIX("assets/FLAME", "assets/SMFLIX").to(self.device)

        # pyrender textured mesh overlay, drawn straight onto the full-resolution frame.
        mesh_faces = self.smflix.smflix.faces_tensor.cpu().numpy().astype(np.int32)
        self.tex = load_texture(texture_path, uv_path, mesh_faces)
        self.render_scene = build_mesh_render_scene(self.tex)
        # One renderer for every input; resized per file before rendering into it.
        self.renderer = self.render_scene['renderer']

        self.detector = YOLO('./pretrained_models/yolov8x.pt')
        self.transform = transforms.ToTensor()
        self.timings = {'yolo2smflix': 0.0, 'e2e': 0.0}

    def close(self):
        """Free the renderer's GL resources. Safe to call more than once."""
        # pyrender's delete() dels its own attributes, so a second call would raise.
        if self.renderer is not None:
            self.renderer.delete()
            self.renderer = None

    def detect_and_infer(self, original_img):
        """Detect the person, crop to their bbox, and run the model on them.

        Only the first usable detection is kept. Smoothing needs a stable person
        identity across frames and there is no tracker to give one, so demo.py commits
        to a single person rather than being inconsistent between the video's two passes.

        Returns (annotation, outputs), or (None, None) when nothing was detected.
        Timed as a whole by the caller (timings['yolo2smflix']).
        """
        original_img_height, original_img_width = original_img.shape[:2]

        yolo_bbox = self.detector.predict(original_img,
                                          device=self.device,
                                          classes=0,
                                          conf=0.5,
                                          save=False,
                                          verbose=False)[0].boxes.xyxy.detach().cpu().numpy()

        for bbox_id in range(len(yolo_bbox)):
            yolo_bbox_xywh = np.zeros((4))
            yolo_bbox_xywh[0] = yolo_bbox[bbox_id][0]
            yolo_bbox_xywh[1] = yolo_bbox[bbox_id][1]
            yolo_bbox_xywh[2] = abs(yolo_bbox[bbox_id][2] - yolo_bbox[bbox_id][0])
            yolo_bbox_xywh[3] = abs(yolo_bbox[bbox_id][3] - yolo_bbox[bbox_id][1])

            bbox = process_bbox(bbox=yolo_bbox_xywh,
                                img_width=original_img_width,
                                img_height=original_img_height,
                                input_img_shape=[256, 256],
                                ratio=1.25)
            if bbox is None:    # degenerate detection, try the next one
                continue

            img_patch, _, _ = generate_patch_image(cvimg=original_img,
                                                   bbox=bbox,
                                                   scale=1.0,
                                                   rot=0.0,
                                                   do_flip=False,
                                                   out_shape=[256, 256])

            img_patch = self.transform(img_patch.astype(np.float32)) / 255
            img_patch = img_patch.unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.smflixnet(img_patch)

            # The head bakes a fixed R = diag(-1, -1, 1) into pd_cam
            # (smflix_head.get_full_proj), so applying it to the translation is just
            # negating x/y -- far cheaper than rotating all ~10.6k vertices. Doing it
            # once here leaves pd_cam as [I | tvec] in OpenCV cam space for everything
            # downstream, extract_annotation included. [I | tvec] is not a white lie:
            # after this the transform really is v + tvec.
            pd_cam = outputs['pd_cam']
            pd_cam[:, :2, 3] *= -1
            pd_cam[:, :3, :3] = torch.eye(3, device=pd_cam.device, dtype=pd_cam.dtype)

            return extract_annotation(outputs, bbox), outputs

        return None, None

    def render_params(self, vis_img, body_param, flame_param, tvec, bbox):
        pd_smflix_dict = self.smflix(body_param, flame_param, pose_type='aa')

        t_render = time.perf_counter()
        verts_cam = pd_smflix_dict['vertices'][0].detach().cpu().numpy() + tvec   # [N, 3]

        # The model sees the bbox as a 256x256 crop, so the same projection on the full
        # image has focal f * bbox_wh / 2 centered on the bbox.
        bw, bh = float(bbox[2]), float(bbox[3])
        cam_param = {
            'fx': MESH_FOCAL * bw / 2.0, 'fy': MESH_FOCAL * bh / 2.0,
            'cx': float(bbox[0]) + bw / 2.0, 'cy': float(bbox[1]) + bh / 2.0,
        }
        mesh_rgb, mesh_mask = render_mesh(
            verts_cam, self.tex, cam_param, self.renderer, self.render_scene)
        vis_img[mesh_mask] = mesh_rgb[mesh_mask]
        self.timings['render'] = time.perf_counter() - t_render

    def render_annotation(self, vis_img, annotation):
        """Rebuild the mesh from a saved annotation dict and draw it onto vis_img.

        Unused by the live paths, which render the model's outputs directly; kept for
        re-rendering a stored JSON (e.g. after an external smoothing pass).
        """
        body_param, flame_param = annotation_to_params(annotation, self.device)
        tvec = np.array(annotation['smplx_params']['cam_trans'], dtype=np.float32)
        self.render_params(vis_img, body_param, flame_param, tvec, annotation['bbox'])

    def process_frame(self, original_img, vis_img):
        """Detect and render in one go, for images and video frames.
        """
        # Per-stage wall-clock spans, kept for console-side profiling.
        self.timings = {'yolo2smflix': 0.0, 'render': 0.0, 'e2e': 0.0}
        t_e2e = time.perf_counter()

        annotation, outputs = self.detect_and_infer(original_img)
        # detect_and_infer is the first thing after t_e2e, so one clock serves both spans.
        self.timings['yolo2smflix'] = time.perf_counter() - t_e2e
        if outputs is not None:
            tvec = outputs['pd_cam'][0, :3, 3].detach().cpu().numpy()
            self.render_params(vis_img, outputs['body_param'], outputs['flame_param'], tvec, annotation['bbox'])

        self.timings['e2e'] = time.perf_counter() - t_e2e
        return np.clip(vis_img, 0, 255).astype(np.uint8), annotation

    def run_image(self, file_path, output_path):
        """Render one image; returns the mesh overlay PNG path, or None on failure."""
        frame = cv2.imread(file_path)
        if frame is None:
            print(f"Cannot open image: {file_path}, skipping...")
            return None

        img_h, img_w = frame.shape[:2]
        self.renderer.viewport_width, self.renderer.viewport_height = img_w, img_h
        original_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
        orig_bgr = frame.copy()  # keep original for side-by-side

        vis_img = cv2.cvtColor(original_img.copy(), cv2.COLOR_RGB2BGR)
        vis_img, annotation = self.process_frame(original_img, vis_img)

        file_name = os.path.splitext(os.path.basename(file_path))[0]
        mesh_path = os.path.join(output_path, f"{file_name}_mesh.png")
        cv2.imwrite(mesh_path, vis_img)
        cv2.imwrite(os.path.join(output_path, f"{file_name}_merged.png"), np.hstack([orig_bgr, vis_img]))

        # Save JSON (PEAR-base wrapper)
        json_data = {
            'source': os.path.basename(file_path),
            'fps': None,
            'width': img_w,
            'height': img_h,
            'frames': {},
        }
        if annotation is not None:
            json_data['frames']['0'] = [annotation]
        json_path = os.path.join(output_path, f"{file_name}.json")
        with open(json_path, 'w') as jf:
            json.dump(json_data, jf, indent=2)
        print(f"Done. JSON saved to {json_path}")
        return mesh_path

    def run_video(self, file_path, output_path, progress_cb=None):
        """Infer and render each frame in one pass, the same path as run_image.

        With the backbone in eval() the per-frame jitter is gone, so there is no
        smoothing here; that was the only reason to hold every frame before rendering.

        progress_cb, when given, is called as progress_cb(done, total) after each
        frame (total straight from CAP_PROP_FRAME_COUNT, so it may be unreliable).
        Returns the mesh overlay MP4 path, or None on failure.
        """
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            print(f"Cannot open video: {file_path}, skipping...")
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = os.path.splitext(os.path.basename(file_path))[0]
        print(f"Input: {file_path} ({orig_w}x{orig_h}, {fps:.1f}fps, {total_frames} frames)")

        # H.264 + yuv420p + faststart so the result plays in a browser (gr.Video);
        # cv2's mp4v writer produces files browsers refuse to play. yuv420p needs
        # even dimensions, so frames are cropped by one pixel where odd.
        even_w, even_h = orig_w - (orig_w % 2), orig_h - (orig_h % 2)
        writer_kwargs = dict(fps=fps, codec='libx264', quality=8, pixelformat='yuv420p',
                             ffmpeg_params=['-movflags', 'faststart'], macro_block_size=None)
        mesh_path = os.path.join(output_path, f"{video_name}_mesh.mp4")
        out = imageio.get_writer(mesh_path, **writer_kwargs)
        out_merged = imageio.get_writer(os.path.join(output_path, f"{video_name}_merged.mp4"), **writer_kwargs)
        self.renderer.viewport_width, self.renderer.viewport_height = orig_w, orig_h

        json_data = {
            'source': os.path.basename(file_path),
            'fps': fps,
            'width': orig_w,
            'height': orig_h,
            'frames': {},
        }
        frame_count = 0
        pbar = tqdm(total=total_frames, desc="Processing", unit="frame", dynamic_ncols=True,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # PEAR-base: JSON key is 0-based no-pad ("0", "1", ...).
                json_key = str(frame_count)
                frame_count += 1

                original_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
                vis_img = cv2.cvtColor(original_img.copy(), cv2.COLOR_RGB2BGR)
                vis_img, annotation = self.process_frame(original_img, vis_img)

                if annotation is not None:
                    json_data['frames'][json_key] = [annotation]
                out.append_data(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)[:even_h, :even_w])
                merged = np.hstack([frame, vis_img])[:even_h]   # width 2*orig_w is always even
                out_merged.append_data(cv2.cvtColor(merged, cv2.COLOR_BGR2RGB))
                pbar.update(1)
                if progress_cb is not None:
                    progress_cb(frame_count, total_frames)
        finally:
            pbar.close()
            cap.release()
            out.close()
            out_merged.close()

        json_path = os.path.join(output_path, f"{video_name}.json")
        with open(json_path, 'w') as jf:
            json.dump(json_data, jf, indent=2)
        print(f"Done. JSON saved to {json_path}")
        return mesh_path

    def run(self, input_files, output_path):
        """Render each input from collect_inputs, skipping ones already done."""
        for file_idx, file_path in enumerate(input_files):
            if len(input_files) > 1:
                print(f"\n[{file_idx+1}/{len(input_files)}] Processing: {file_path}")

            # Skip if the output JSON already exists (resume support)
            out_name = os.path.splitext(os.path.basename(file_path))[0]
            if os.path.exists(os.path.join(output_path, f"{out_name}.json")):
                print(f"Already processed, skipping: {out_name}.json")
                continue

            if os.path.splitext(file_path)[1].lower() in IMAGE_EXTENSIONS:
                self.run_image(file_path, output_path)
            else:
                self.run_video(file_path, output_path)


def inference(config_name, devices, input_path, output_path, model_path, texture_path, uv_path):
    """Batch entry point: render every video/image under input_path to output_path."""
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    input_files = collect_inputs(input_path)
    if not input_files:
        print(f"No video/image files found in {input_path}")
        return
    if len(input_files) > 1:
        print(f"Found {len(input_files)} file(s) in {input_path}")

    demo = Demo(config_name, devices, model_path, texture_path, uv_path)
    try:
        demo.run(input_files, output_path)
    finally:
        demo.close()


_worker = ThreadPoolExecutor(max_workers=1)
_demo = None
_demo_args = None
_output_root = 'outputs_ui'


def _get_demo():
    # Warmed up at startup (__main__ submits this to _worker before launch), so
    # requests only ever see an already-loaded Demo.
    global _demo
    if _demo is None:
        _demo = Demo(*_demo_args)
    return _demo


def _session_dir():
    out_dir = os.path.join(_output_root, uuid.uuid4().hex[:8])
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _image_job(file_path):
    mesh_path = _get_demo().run_image(file_path, _session_dir())
    if mesh_path is None:
        raise gr.Error('Could not read the uploaded image.')
    return mesh_path


def _video_job(file_path, progress=None):
    progress_cb = None
    if progress is not None:
        def progress_cb(done, total):
            # CAP_PROP_FRAME_COUNT can be bogus; None renders an unknown-total bar.
            progress((done, total if total > 0 else None), unit='frames')
    mesh_path = _get_demo().run_video(file_path, _session_dir(), progress_cb=progress_cb)
    if mesh_path is None:
        raise gr.Error('Could not open the uploaded video.')
    return mesh_path


def ui_run_image(image_path):
    if image_path is None:
        raise gr.Error('Upload an image first.')
    # .result() re-raises worker-side exceptions (incl. gr.Error) on this thread.
    return _worker.submit(_image_job, image_path).result()


def ui_run_video(video_path, progress=gr.Progress()):
    if video_path is None:
        raise gr.Error('Upload a video first.')
    ctx = contextvars.copy_context()
    return _worker.submit(ctx.run, _video_job, video_path, progress).result()


# Gradio picks its UI language from the browser locale and has no official way to
# pin it. launch(head=...) is injected by the frontend only after the locale is
# already chosen, so the override must be baked into the served HTML instead.
_FORCE_EN_SCRIPT = (b"<script>"
                    b"Object.defineProperty(navigator,'language',{get:()=>'en-US'});"
                    b"Object.defineProperty(navigator,'languages',{get:()=>['en-US','en']});"
                    b"</script>")


class _ForceEnglishMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if not response.headers.get('content-type', '').startswith('text/html'):
            return response
        body = b''
        async for chunk in response.body_iterator:
            body += chunk
        body = body.replace(b'<head>', b'<head>' + _FORCE_EN_SCRIPT, 1)
        headers = dict(response.headers)
        headers.pop('content-length', None)
        return Response(content=body, status_code=response.status_code,
                        headers=headers, media_type='text/html')


def build_ui():
    with gr.Blocks(title='SMFLIXnet Demo') as ui:
        gr.Markdown(
            '# SMFLIXnet Demo\n'
            'Upload an image or a video; the reconstructed SMFLIX mesh is rendered on top of it.'
        )
        with gr.Tab('Image'):
            with gr.Row():
                img_in = gr.Image(label='Input Image', type='filepath', sources=['upload', 'clipboard'])
                img_out = gr.Image(label='Mesh Overlay', interactive=False)
            img_btn = gr.Button('Run', variant='primary')
            img_btn.click(ui_run_image, inputs=[img_in], outputs=[img_out])
        with gr.Tab('Video'):
            with gr.Row():
                vid_in = gr.Video(label='Input Video', sources=['upload'])
                vid_out = gr.Video(label='Mesh Overlay', interactive=False)
            vid_btn = gr.Button('Run', variant='primary')
            vid_btn.click(ui_run_video, inputs=[vid_in], outputs=[vid_out])
    return ui


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_name', '-c', default="infer", type=str)
    parser.add_argument('--devices', '-d', default='0', type=str)
    parser.add_argument('--model_path', default="pretrained_models/smflixnet.pt", type=str, help='Path to pretrained model checkpoint')
    parser.add_argument('--texture_path', default='assets/SMFLIX/smflix_texture.png', type=str, help='Path to SMPLX texture PNG (teeth region pre-painted)')
    parser.add_argument('--uv_path', default='assets/SMFLIX/smflix_uv.npz', type=str, help='Path to per-face-corner UVs matching --texture_path (must include teeth)')
    parser.add_argument('--output_root', default='outputs', type=str, help='Where per-session results are written')
    parser.add_argument('--port', default=7860, type=int)
    parser.add_argument('--share', action='store_true', help='Create a public Gradio link')
    args = parser.parse_args()
    print("Command Line Args: {}".format(args))

    _demo_args = (args.config_name, args.devices, args.model_path, args.texture_path, args.uv_path)
    _output_root = args.output_root

    print('Loading model...')
    _worker.submit(_get_demo).result()
    print('Model ready.')

    build_ui().queue().launch(server_port=args.port, share=args.share, inbrowser=True,
                              theme=gr.themes.Soft(),
                              app_kwargs={'middleware': [Middleware(_ForceEnglishMiddleware)]},
                              allowed_paths=[os.path.abspath(_output_root)])
