# SiVT: Sentence-Inspired Video Tokenization with MLLM for AI-Generated Video Detection

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11729937">
    <img src="https://img.shields.io/badge/Paper-IEEE_Xplore-red" alt="Paper on IEEE Xplore">
  </a>
  <a href="https://ieeexplore.ieee.org/xpl/conhome/11728400/proceeding">
    <img src="https://img.shields.io/badge/Venue-IJCNN%202026-green" alt="IJCNN 2026">
  </a>
</p>

Official repository for the **IJCNN 2026** main track paper:

> **“SiVT: Sentence-Inspired Video Tokenization with MLLM for AI-Generated Video Detection”**

**Authors:** Junjie She, Peisong He, Haonan Qiu, Leyao Zhu, Weina Niu.

---

## 🚀 News
- **[2026.12]** Our Codes have released.
- **[2026.03]** Good News! Our paper has been accepted by IJCNN 2026!
- **[2026.02]** We have released the official repository for SiVT.

## 📖 Overview

SiVT introduces **Sentence-Inspired Video Tokenization** for AI-generated video detection. By organizing video frames and optical flow into structured sequences, SiVT connects visual dynamics with language syntax and uses a frozen multimodal large language model (MLLM) to extract authenticity-related features.

![SiVT Model Architecture](pic/framework.png)

*Figure: The framework of SiVT, from Subject–Verb–Object video reconstruction to authenticity classification.*

## 🛠️ Methodology

**SiVT** redefines video data as a structured, linguistic-like sequence through four components:

* **SVO Reconstruction**: We reorganize raw video into **Subject–Verb–Object** triplets $[f_t, o_t, f_{t+1}]$, where video frames $f_t$ act as nouns and inter-frame optical flows $o_t$ act as verbs.
* **Syntactic Alignment**: The visual stream is partitioned into discrete “vision sentences,” anchored by **timestamp tokens** and **comma separators** to emulate natural language syntax.
* **Cross-Modal Inference**: These structured sequences are jointly embedded with textual probes into a frozen **VideoLLaMA3** backbone to extract high-level semantic features.
* **Authenticity Classification**: A lightweight, trainable **MLP classifier** processes the final hidden states to predict whether the video is **Real** or **AI-generated**.

## Deployment

The pipeline has four stages: **SVO reconstruction → feature extraction → classifier training → evaluation**. The following sections cover the main setup steps; the **[Deployment Guide](DEPLOYMENT_GUIDE.md)** provides complete commands, parameter descriptions, and cache handling.

### 1. Environment installation

The deployment environment targets **Linux with NVIDIA CUDA GPUs**. Install Miniconda and run the following commands from the project root, adjusting `--conda-root` to your installation:

```bash
bash scripts/install_env.sh --conda-root "$HOME/miniconda3" --env-name sivt
source "$HOME/miniconda3/bin/activate" "$HOME/miniconda3/envs/sivt"
```

The installer sets up Python 3.10, PyTorch 2.4.0 with CUDA 11.8, FFmpeg, and the pinned dependencies in [requirements.txt](requirements.txt), then installs SiVT as an editable package. The default attention backend is SDPA.

### 2. Model downloads

Download the frozen **VideoLLaMA3-7B** backbone and the **RAFT-things** optical-flow checkpoint:

```bash
python scripts/download_model.py \
  --component videollama3 \
  --model-dir models/VideoLLaMA3-7B

python scripts/download_model.py \
  --component raft \
  --raft-weights models/raft/raft-things.pth
```

The downloader supports resuming interrupted transfers and checks file integrity. Model assets are stored under `models/`. See [model download details](DEPLOYMENT_GUIDE.md#model-downloads) for the pinned snapshot and offline verification command.

### 3. Dataset organization

Each dataset root contains `0_real/` for real videos and `1_fake/` for AI-generated videos. Subdirectories for different sources are supported.

```text
data/
├── train/
│   ├── 0_real/
│   │   └── real_001.mp4
│   └── 1_fake/
│       └── fake_001.mp4
└── test/
    ├── 0_real/
    │   └── heldout_real_001.mp4
    └── 1_fake/
        └── heldout_fake_001.mp4
```

Use `--data-dir` to select a dataset root. The training source is split internally into training, validation, and test subsets; `data/test` is reserved for independent evaluation. Keep source material independent between these datasets.

### 4. Run the pipeline

| Stage | Entry point | Output |
| --- | --- | --- |
| SVO reconstruction | [preprocess_svo.py](preprocess_svo.py) | Cached consecutive RGB frames and adjacent optical flow. |
| Feature extraction | [extract_features.py](extract_features.py) | Frozen VideoLLaMA3 features in an `.npz` archive. |
| Classifier training | [train.py](train.py) | MLP checkpoint, training-set standardizer, and validation/test metrics. |
| Independent evaluation | [eval.py](eval.py) | Accuracy, ROC-AUC, and per-video predictions. |

Follow the [step-by-step deployment example](DEPLOYMENT_GUIDE.md#three-gpu-deployment) to run all four stages. Preprocessing and training require a seed selected locally for your deployment; the guide explains how to set and reuse it.

After downloading the models and preparing the data, inspect the environment with:

```bash
python scripts/check_setup.py --data-dir data/train
```

All entry points accept `--help`. Run outputs are stored under the selected `outputs/` directory, and completed per-video caches can be reused after an interruption.

### GPU configurations

**The three-GPU configuration in the guide is an example.** Each stage can select one or multiple GPUs through `--devices`, and different stages may use different device counts.

* **SVO reconstruction** starts one worker per selected GPU to process different videos.
* **Feature extraction** supports one model spanning multiple GPUs or independent model replicas. `--gpus-per-model` controls the number of GPUs per replica and must divide the selected GPU count.
* **Classifier training and evaluation** support single-GPU execution and multi-GPU DataParallel. For multi-GPU training, the global batch size must be divisible by the GPU count and provide at least two samples per GPU.

For example, feature extraction can use:

| Configuration | Arguments |
| --- | --- |
| One GPU | `--devices cuda:0` |
| One model across three GPUs | `--devices cuda:0 cuda:1 cuda:2 --gpus-per-model 3` |
| Two replicas, each using two GPUs | `--devices cuda:0 cuda:1 cuda:2 cuda:3 --gpus-per-model 2` |

Choose a configuration that fits the model and video context in GPU memory. More options are documented in [Other GPU configurations](DEPLOYMENT_GUIDE.md#other-gpu-configurations).

### Project structure

```text
.
├── preprocess_svo.py       # SVO reconstruction
├── extract_features.py     # Frozen MLLM feature extraction
├── train.py                # Classifier training
├── eval.py                 # Independent evaluation
├── src/sivt/               # Pipeline implementation
├── Raft/                   # RAFT inference source
├── scripts/                # Environment, model download, and setup utilities
├── DEPLOYMENT_GUIDE.md     # Detailed deployment instructions
└── pic/framework.png       # SiVT framework figure
```

## 🔗 Acknowledgments

We sincerely thank the following open-source projects for their contributions to the community:

* [VideoLLaMA3](https://github.com/DAMO-NLP-SG/VideoLLaMA3) — For video-language modeling.
* [RAFT](https://github.com/princeton-vl/RAFT) — For optical-flow estimation.
* [MM-Det](https://github.com/SparkleXFantasy/MM-Det) — For providing the DVF datasets.

## 📜 License

SiVT code is released under the [Apache License 2.0](LICENSE). Vendored RAFT source retains its BSD 3-Clause license. See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream source attributions and model terms.

## 📧 Contact

If you have any questions or are interested in our work, please feel free to contact:

- **Junjie She**: [junjieshe@stu.scu.edu.cn](mailto:junjieshe@stu.scu.edu.cn)

## Citation

If you use SiVT in your research, please cite our paper:

```bibtex
@inproceedings{She2026sivt,
  author    = {She, Junjie and He, Peisong and Qiu, Haonan and Zhu, Leyao and Niu, Weina},
  title     = {{SiVT}: Sentence-Inspired Video Tokenization with {MLLM} for {AI}-Generated Video Detection},
  booktitle = {2026 International Joint Conference on Neural Networks (IJCNN)},
  year      = {2026},
  month     = {June},
  pages     = {1--7},
  publisher = {IEEE},
  doi       = {10.1109/ijcnn69854.2026.11729937},
  url       = {https://doi.org/10.1109/ijcnn69854.2026.11729937}
}
```
