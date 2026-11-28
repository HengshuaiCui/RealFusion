<h1 align="center">
  RealFusion: Rethinking Infrared and Visible Image Fusion From a Modality-Invariant Perspective
</h1>


<p align="center">
  <strong>Hengshuai Cui, Wenda Zhao, Haipeng Wang, Jun Yan, Hao Liu</strong>
</p>


<p align="center">
  <strong>IEEE Transactions on Image Processing (TIP), 2026</strong>
</p>


<p align="center">
  <a href="https://doi.org/10.1109/TIP.2026.3737049">
    <img src="https://img.shields.io/badge/IEEE-Paper-00629B?logo=ieee&logoColor=white" alt="Paper">
  </a>
  <a href="https://github.com/HengshuaiCui/RealFusion">
    <img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub">
  </a>
  <a href="mailto:cuihengshuai@mail.dlut.edu.cn">
    <img src="https://img.shields.io/badge/Email-Contact-EA4335?logo=gmail&logoColor=white" alt="Contact">
  </a>
</p>


---

This repository is the official implementation of **RealFusion**, published in IEEE Transactions on Image Processing (TIP), 2026.

## 📢 News

- **[2026]** 🎉 Our paper has been published in IEEE Transactions on Image Processing (TIP).

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/HengshuaiCui/RealFusion.git
cd RealFusion
```

### 2. Create a virtual environment

```bash
conda create -n realfusion python=3.7.13
conda activate realfusion
```

## 📂 Dataset Preparation

Download the corresponding datasets and place them in the `dataset/test/` directory. The datasets should be organized as follows:

```text
RealFusion/
├── dataset/
│   └── test/
│       ├── mfnet/
│       │   ├── ir/
│       │   └── rgb/
│       ├── potsdam/
│       │   ├── ir/
│       │   └── rgb/
│       └── whu/
│           ├── ir/
│           └── rgb/
```

## 📦 Pretrained Models

Download the pretrained model weights from [Google Drive](https://drive.google.com/drive/folders/1Rq4p00scV3yH6aMZOQjVW6CP6XpB5Kgc).

## 🚀 Inference

After preparing the datasets and pretrained model weights, run the inference script according to the corresponding dataset configuration.

<!--
Replace this command with the actual inference command.

```bash
python test.py --dataset MFNet
```

-->

## 📝 Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{cui2026realfusion,
  author  = {Cui, Hengshuai and Zhao, Wenda and Wang, Haipeng and Yan, Jun and Liu, Hao},
  journal = {IEEE Transactions on Image Processing},
  title   = {RealFusion: Rethinking Infrared and Visible Image Fusion From a Modality-Invariant Perspective},
  year    = {2026},
  volume  = {35},
  pages   = {10888--10902},
  doi     = {10.1109/TIP.2026.3737049}
}
```
