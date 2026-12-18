# NSARM
NSARM: Next-Scale Autoregressive Modeling for Robust Real-World Image Super-Resolution (NeurIPS 2026)

<a href='https://openreview.net/pdf?id=Je4yvolgRa'><img src='https://img.shields.io/badge/OpenReview-Paper-blue.svg'></a> &nbsp;&nbsp;

Authors: [Xiangtao Kong](https://scholar.google.com/citations?hl=en&user=lueNzSgAAAAJ), [Rongyuan Wu](https://scholar.google.com/citations?user=A-U8zE8AAAAJ&hl=en&oi=ao), [Shuaizheng Liu](https://scholar.google.com/citations?hl=en&user=ZCDjTn8AAAAJ), [Lingchen Sun](https://scholar.google.com/citations?hl=en&user=wzdCc-QAAAAJ), and [Lei Zhang](https://scholar.google.com/citations?user=tAK5l1IAAAAJ&hl=en&oi=ao)


## Abstract
Most recent real-world image super-resolution (Real-ISR) methods employ pre-trained text-to-image (T2I) diffusion models to synthesize the high-quality image either from random Gaussian noise or directly from the input low-quality image. These approaches train ControlNet or LoRA modules while keeping the pre-trained model fixed, which often introduces over-enhanced artifacts and hallucinations, suffering from limited robustness to inputs with varying degradations. Recent visual autoregressive (AR) models, such as pre-trained Infinity, can provide strong T2I generation capabilities while offering superior efficiency by using the bitwise next-scale prediction strategy. Building upon next-scale prediction, we introduce a robust Real-ISR framework with a generation pathway control mechanism, namely Next-Scale Autoregressive Modeling (NSARM). Specifically, we train NSARM in two stages: a transformation network is first trained to map the input low-quality image to preliminary scales, followed by an end-to-end full-model AR fine-tuning. Such a comprehensive fine-tuning enhances the robustness of NSARM in Real-ISR tasks without compromising its generative capability. Extensive quantitative and qualitative evaluations demonstrate that as a pure AR model, NSARM achieves superior visual results over existing Real-ISR methods, with fast inference speed and comparable fidelity. Most importantly, it demonstrates much higher robustness to varying input quality, showing stronger generalization performance.

:star: If NSARM is helpful to your images or projects, please help star this repo. Thanks! :hugs:


## 🔎 Overview Framework

![Demo Image](readme_img/NSARM_Overview.png)

## 📌 Quantitative Results

### NSARM achieves the best general performance in perception metrics across various datasets.

![Demo Image](readme_img/main_results.png)

### NSARM demonstrates much higher robustness, showing stronger generalization performance.

![Demo Image](readme_img/robustness.png)

### NSARM demonstrates substantial inference speed advantages over comparable methods.

<div align="center">
  <img src="readme_img/time.png" alt="Demo Image" width="500">
</div>

## 📷 Visual Results

### NSARM achieves superior visual results over existing Real-ISR methods.

![Demo Image](readme_img/visual_01.png)

![Demo Image](readme_img/visual_gen.png)
<!-- ![Demo Image](readme_img/morevisual2_01.png)
![Demo Image](readme_img/morevisual3_01.png)
![Demo Image](readme_img/morevisual4_01.png) -->


## ⚙️ Dependencies and Installation

```bash
git clone https://github.com/Xiangtaokong/NSARM
cd NSARM

# create an environment with python >= 3.10
conda create -n NSARM python=3.10
conda activate NSARM
pip install -r requirements.txt
```

OR refer to the environment of [BasicSR](https://github.com/XPixelGroup/BasicSR) and [Infinity](https://github.com/FoundationVision/Infinity).

## 🚀 Inference

This release provides **a single checkpoint** that produces two output variants via post-processing:

- **NSARM (with refinement)**: higher fidelity (PSNR/SSIM/LPIPS)
- **NSARM (without refinement)**: higher perceptual quality (MUSIQ/CLIPIQA/TOPIQ)

Both variants correspond to the two NSARM rows in Table 1 of the paper.

#### Step 1: Download pretrained models

Download pretrained [VAE](https://huggingface.co/FoundationVision/Infinity/blob/main/infinity_vae_d56_f8_14_patchify.pth) and [T5](https://huggingface.co/google/flan-t5-xl/tree/main).

> ### 📥 NSARM Checkpoints
>
> | Release | Download | Key | Notes |
> |---|---|---|---|
> | **`NSARM_final.pth`** — Final (recommended) | [Baidu Drive](https://pan.baidu.com/s/1mJjaDD2epM7aQ5MbEdpmsQ?pwd=g8zt) | `g8zt` | **The final released checkpoint. All results reported in the paper are aligned with it.** |
> | `NSARM.pth` — earlier release (legacy) | [Baidu Drive](https://pan.baidu.com/s/17cs6Tu0t_ud4lQX-SfgMHw?pwd=eqhc) · [Google Drive](https://drive.google.com/drive/folders/1AFTGsTjvvaQvjzlG7x606tFJdmi-9n_4?usp=sharing) | `eqhc` | Previously released checkpoint, kept for the reproducibility of earlier results. Superseded by `NSARM_final.pth`. |
>
> **Place the final checkpoint at** `checkpoints/NSARM_final.pth`.
>
> *Legacy `NSARM.pth` on Baidu Drive is split into `NSARM_part_*` files: `cat NSARM_part_* > NSARM.pth` (md5 `16905db52d64fd44c365b6a963a6598d`).*

#### Step 2: Prepare input data

Each test set requires a `.jsonl` metadata file (one line per image):
```json
{"image_path": "path/to/LQ_input.png", "h_div_w": 1.0, "long_caption": "A ..."}
```

Example files for DRealSR, RealSR, and RP60 are provided in `data/test/path_caption/`. Update `image_path` to point to your local LQ images. The `long_caption` field can be generated with any image captioning model (we used LLaVA-1.5-13B).

#### Step 3: Edit paths and run

Edit the path variables at the top of `scripts/run_pipeline.sh`, then:

```bash
bash scripts/run_pipeline.sh
```

This runs inference and post-processing in sequence. Results are saved to:
```
results/final/
  NSARM_A_fused_refine/   ← with refinement
  NSARM_F_no_refine/      ← without refinement
```



## 🏋️ Training

Training data should be 1024×1024 paired LQ/HQ images, organized as jsonl files in the format `1.000_<count>.jsonl` (aspect ratio underscore image count). Edit the path variables at the top of each script before running.

#### Stage 1: Train the transformation network

Only the transformation network is trained; the pre-trained Infinity backbone stays frozen.

```bash
bash scripts/train_stage1.sh
```

Set `--rush_resume` to the pre-trained Infinity-8B weights (`INF_8B_original.pth`).

#### Stage 2: Full model fine-tuning

End-to-end AR fine-tuning on the Real-ISR task, starting from the Stage 1 checkpoint (the transformation network is kept fixed).

```bash
bash scripts/train_stage2.sh
```

Set `--rush_resume` to the Stage 1 output checkpoint.

#### (Optional) Train the Refiner

Trains only the refinement head on top of the frozen Stage 2 model, which enables the "with refinement" variant.

```bash
bash scripts/train_refiner.sh
```

Set `--rush_resume` to the Stage 2 checkpoint.

## ❤️ Acknowledgments

This project is based on [BasicSR](https://github.com/XPixelGroup/BasicSR) and [Infinity](https://github.com/FoundationVision/Infinity).

## 📧 Contact

If you have any questions, please feel free to contact: `xiangtao.kong@connect.polyu.hk`

## 🎓 Citation

If our code helps your research or work, please consider citing our paper:

```bibtex
@article{kong2025nsarm,
  title={NSARM: Next-Scale Autoregressive Modeling for Robust Real-World Image Super-Resolution},
  author={Kong, Xiangtao and Wu, Rongyuan and Liu, Shuaizheng and Sun, Lingchen and Zhang, Lei},
  journal={arXiv preprint arXiv:2510.00820},
  year={2025}
}
```

## 🎫 License

This project is released under the [MIT license](LICENSE).
