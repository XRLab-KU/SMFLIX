# SMFLIX-Set

SMFLIX is trained and evaluated on four datasets: **UBody**, **Motion-X++**, **SignAvatar**, and **Talkshow**.
The videos come from each dataset's official source; the SMFLIX annotations and the train/valid/test splits are provided separately.
All datasets are for non-commercial research use only. Follow each dataset's license.

## 1. Download

Make a folder `SMFLIX-Set/` with one subfolder per dataset, and put the downloaded files into it as they are (no need to unzip):

- [UBody](https://docs.google.com/forms/d/e/1FAIpQLSehgBP7wdn_XznGAM2AiJPiPLTqXXHw5uX9l7qeQ1Dh9HoO_A/viewform): submit the registration form, then put `videos.zip` into `SMFLIX-Set/UBody/`.
- [Motion-X++](https://docs.google.com/forms/d/e/1FAIpQLSeb1DwnzGPxXWWjXr8cLFPAYd3ZHlWUtRDAzYoGvAKmS4uBlA/viewform): submit the registration form, then put the video zips of
  `animation`, `haa500`, `humman`, `idea400`, `kungfu`, `music`, `perform` into `SMFLIX-Set/Motion-X++/`.
- [SignAvatar](https://drive.google.com/file/d/1VX7n0jjW0pW3GEdgOks3z8nqE6iI6EnW/view?usp=sharing): put `train_rgb_front_clips.zip` into `SMFLIX-Set/SignAvatar/`.
- Talkshow: nothing to download; step 2 gets the videos from YouTube.
- SMFLIX annotations + splits: fill in the [request form](https://docs.google.com/forms/d/e/1FAIpQLSds_IIsLQ1-ORhYdzu3EPJWA6nBTSKblAz0P3-tSvx-s0uiUA/viewform?usp=dialog) to get the download link, and unzip the downloaded file into `SMFLIX-Set/`. Each dataset folder then has its `annot.zip` and `split/`.

## 2. Prepare

Run one command (needs `ffmpeg` on `PATH` for Talkshow):

```bash
python data/prepare.py --root /path/to/SMFLIX-Set               # frames of the test split
python data/prepare.py --root /path/to/SMFLIX-Set --split all   # frames of train, valid and test
```

It unzips the files, downloads and cuts the Talkshow clips, and extracts the frames into `images/`.

- `test` keeps every frame; `train` and `valid` keep every 8th frame (`000001`, `000009`, `000017`, ...).
- If it stops or Talkshow downloads fail (YouTube often returns HTTP 403), run it again; finished steps are skipped.
- `--dataset talkshow ubody` prepares only those datasets.
- 6 Talkshow videos (203 `train` clips) can no longer be downloaded and are left out.
- Afterwards the zips and `Talkshow/raw_videos/` can be deleted.

## 3. Directory structure

```
SMFLIX-Set/
├── UBody/
│   ├── annot/<category>/<source>/<scene>/<scene>.json
│   ├── split/{train,valid,test}.txt
│   ├── videos/<category>/<source>/<scene>/<scene>.mp4
│   └── images/<category>/<source>/<scene>/<scene>/000001.png
├── Motion-X++/
│   ├── annot/<category>/<clip>.json
│   ├── split/{train,valid,test}.txt
│   ├── videos/<category>/<clip>.mp4
│   └── images/<category>/<clip>/frame_000001.jpg
├── SignAvatar/
│   ├── annot/<clip>.json
│   ├── split/{train,valid,test}.txt
│   ├── raw_videos/<clip>.mp4
│   └── images/<clip>/frame_000001.jpg
└── Talkshow/
    ├── annot/<host>/<video>/<clip>.json
    ├── split/{train,valid,test}.txt
    ├── raw_videos/<host>/<video>
    ├── videos/<host>/<video>/<clip>.mp4
    └── images/<host>/<video>/<clip>/000001.jpg
```