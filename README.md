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
