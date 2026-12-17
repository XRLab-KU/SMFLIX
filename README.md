## SMFLIX
**SMFLIX: A Unified Body-Head Model for Real-Time Expressive
Human Mesh Recovery**\
Seokhyeon Heo, Yunseong Oh, and Youngwoon Cha


[![ProjectPage](https://img.shields.io/badge/-Project%20Page-lightgrey?logo=Google%20Chrome&color=informational&logoColor=white)](https://xrlabku.webflow.io/papers/smflix)
[![Youtube](https://img.shields.io/badge/-Youtube-red?logo=youtube&logoColor=white)](https://youtu.be/dxe43umOt6w)

<p align="center">
  <img src="assets/img/teaser.png" width="700">
</p>


## Installation
1. Install the dependencies (Tested with Python 3.10 and CUDA 12.8.)
```Bash
conda create -n smflix python=3.10 -y
conda activate smflix
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation
pip install "git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da" --no-build-isolation
```
**Note**: Both zip files are password-protected. Please use the password provided to you (check the [project page](https://xrlabku.webflow.io/papers/smflix)).
- SMFLIX: Download [SMFLIX](https://drive.google.com/file/d/1DJ34hzrtLy04ABHo4dYFir8gYYAIvXpN/view?usp=sharing) and unzip it into the `assets` folder. Make sure the extracted files match the structure below.
- SMFLIXNet: Download [SMFLIXNet](https://drive.google.com/file/d/1hIXuJKandA10GOQSXNTanGKXTCpcTxXA/view?usp=sharing), unzip it, and place `smflixnet.pt` in the `pretrained_models`.

```
assets/
└── SMFLIX/
    ├── SMFLIX_NEUTRAL.npz
    ├── smflix_texture.png
    └── smflix_uv.npz
pretrained_models/
├── smflixnet.pt
```

## Demo
```bash
python demo.py
```
1. Open `http://localhost:7860` in your browser.
2. Upload an image or a video, then click **Run**. Example images are provided in `example/`.
3. The reconstructed mesh is overlaid on the input and saved under `outputs/`, along with the predicted SMFLIX parameters (JSON).

<img src="assets/img/output.png" alt="Result" width="600">

## Training
1. Prepare SMFLIX-Set with the frames of all splits by following [data/README.md](data/README.md):
```bash
python data/prepare.py --root /path/to/SMFLIX-Set --split all
```
2. Download the pretrained weights into `pretrained_models/`:
- PEAR-H: download [pear_model.pt](https://huggingface.co/BestWJH/PEAR_models/resolve/main/pear_model.pt) from Hugging Face ([BestWJH/PEAR_models](https://huggingface.co/BestWJH/PEAR_models)).
- SMIRK: download [SMIRK_em1.pt](https://drive.google.com/file/d/1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE/view?usp=sharing). 
- ViTPose-H: download the ViTPose-H weights (MS COCO, 256x192, classic decoder) from the [ViTPose model zoo](https://github.com/ViTAE-Transformer/ViTPose#results-from-this-repo-on-ms-coco-val-set-single-task-training) ([OneDrive](https://1drv.ms/u/s!AimBgYV7JjTlgShLMI-kkmvNfF_h?e=dEhGHe)) and rename the file to `vitpose-h.pth`.
3. Fill in the [request form](https://docs.google.com/forms/d/e/1FAIpQLSds_IIsLQ1-ORhYdzu3EPJWA6nBTSKblAz0P3-tSvx-s0uiUA/viewform?usp=dialog) to get the download link of `body_models.zip`, and unzip it into the `assets` folder.
```
assets/
└── body_models/
    ├── MANO_SMPLX_vertex_ids.pkl
    ├── SMPL_NEUTRAL.pkl
    ├── SMPL_to_J19.pkl
    ├── SMPLX_to_J14.pkl
    ├── body_verts_smplx.npy
    ├── smpl_mean_params.npz
    ├── smplx2smpl.pkl
    └── smplx_tex.obj
pretrained_models/
├── pear_model.pt
├── SMIRK_em1.pt
└── vitpose-h.pth
```
4. Train:
```bash
python train.py --data_root /path/to/SMFLIX-Set
```

## Evaluation
1. Prepare SMFLIX-Set by following [data/README.md](data/README.md).
2. Run inference and evaluation on the test split of all four datasets:
```bash
python -m eval.run --data_root /path/to/SMFLIX-Set
```
`outputs/eval/eval.txt` reports, averaged over all test frames of the four datasets:
- PVE and PA-PVE (mm) of the whole mesh, body, hands, and face.
- Cumulative aperture-ratio error of the lips and eyes over the face-valid samples, per threshold, for opening and closure (Figure 9 of the paper).

## Citation
```bibtex
@article {cha2026smflix,
   title={SMFLIX: A Unified Body-Head Model for Real-Time Expressive Human Mesh Recovery},
   author={Heo, Seokhyeon and Oh, Yunseong and Cha, Youngwoon},
   journal={Mathematics},
   volume={14},
   number={18},
   articleno={3287},
   numpages = {29},
   year={2026},
   issue_date = {September 2026},
   month = {sep},
   publisher={MDPI},
   address = {Seoul, Korea},
   keywords = {expressive human mesh recovery; parametric human model; 3D human reconstruction; 3D face reconstruction; human performance capture; digital human},
   doi = {https://doi.org/10.3390/math14183287},
   url = {https://www.mdpi.com/2227-7390/14/18/3287}
}
```
