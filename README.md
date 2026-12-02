# SiVT: Sentence-Inspired Video Tokenization with MLLM for AI-Generated Video Detection

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11729937">
    <img src="https://img.shields.io/badge/Paper-PDF-red">
  </a>
  <a href="https://ieeexplore.ieee.org/xpl/conhome/11728400/proceeding">
    <img src="https://img.shields.io/badge/Venue-IJCNN%202026-green">
  </a>
</p>

Official repository for the **IJCNN 2026** main track paper: 
> **“SiVT: Sentence-Inspired Video Tokenization with MLLM for AI-Generated Video Detection”**

**Authors:** Junjie She, Peisong He, Haonan Qiu, Leyao Zhu, Weina Niu.

---

## 🚀 News
- **[2026.12]** Our Code has Released.
- **[2026.03]** Good News! Our paper has been accepted by IJCNN 2026!
- **[2026.02]** We have released the official repository for SiVT.

## 📖 Overview

![SiVT Model Architecture](pic/framework.png)
*Figure: The framework of SiVT. We propose a Sentence-Inspired Video Tokenization method that leverages MLLM to enhance AI-generated video detection.*


## 🛠️ Methodology

**SiVT** (Sentence-inspired Video Tokenization) redefines video data as a structured, linguistic-like sequence to activate MLLM's inherent sensitivity to generation artifacts.

* **SVO Reconstruction**: We reorganize raw video into **Subject-Verb-Object** triplets $[f_t, o_t, f_{t+1}]$, where video frames $f_t$ act as nouns and inter-frame optical flows $o_t$ act as verbs.
* **Syntactic Alignment**: The visual stream is partitioned into discrete "vision sentences," anchored by **timestamp tokens** and **comma separators** to emulate natural language syntax.
* **Cross-Modal Inference**: These structured sequences are jointly embedded with textual probes into a frozen **VideoLLaMA3** backbone to extract high-level semantic features.
* **Authenticity Classification**: A lightweight, trainable **MLP classifier** processes the final hidden states to predict whether the video is **Real** or **AI-generated**.


## Reproduction

The pipeline consists of four stages: SVO reconstruction, frozen VideoLLaMA3 feature extraction, MLP training, and independent evaluation. Each stage has a separate Python entry point. The commands below use three GPUs; device selection and batching parameters can be changed independently for each stage.

- [Environment installation](#environment-installation)
- [Model downloads](#model-downloads)
- [Dataset organization](#dataset-organization)
- [Project structure](#project-structure)
- [Video processing and model configuration](#video-processing-and-model-configuration)
- [Three-gpu reproduction](#three-gpu-reproduction)
- [Other GPU configurations](#other-gpu-configurations)
- [Configurable parameters](#configurable-parameters)
- [Outputs and resuming interrupted extraction](#outputs-and-resuming-interrupted-extraction)
- [Tests](#tests)

### Environment installation

Run the following commands from the repository root. Install Miniconda first and set `--conda-root` to its installation directory. The installer creates the environment and stores Conda/pip package caches under that directory.

```bash
bash scripts/install_env.sh --conda-root "$HOME/miniconda3" --env-name sivt
```

```bash
source "$HOME/miniconda3/bin/activate" "$HOME/miniconda3/envs/sivt"
```

The environment uses Python 3.10, PyTorch 2.4.0 with CUDA 11.8, torchvision 0.19.0, transformers 4.46.3, accelerate 1.0.1, and the pinned dependencies in [requirements.txt](requirements.txt). The installer also installs FFmpeg and registers the project as an editable package. A working NVIDIA driver and `curl` are required. The default SDPA attention backend does not require FlashAttention or the optional RAFT CUDA extension.

The installation script accepts `--conda-root PATH` and `--env-name NAME`. If `--conda-root` is omitted, it uses the root containing `CONDA_EXE`, or `$HOME/miniconda3`. Temporary installation files are stored in `.runtime/tmp/`.

To register an existing environment after obtaining the source:

```bash
python -m pip install --no-build-isolation -e .
```

### Model downloads

Download VideoLLaMA3-7B from [DAMO-NLP-SG/VideoLLaMA3-7B](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-7B):

```bash
python scripts/download_model.py \
  --component videollama3 \
  --model-dir models/VideoLLaMA3-7B \
  --workers 4
```

Download the official RAFT-things checkpoint:

```bash
python scripts/download_model.py \
  --component raft \
  --raft-weights models/raft/raft-things.pth
```

VideoLLaMA3 is pinned to revision `d5b763e368861e7f5096e7ff1b49f92fbccf8ae6`. [assets/videollama3-manifest.json](assets/videollama3-manifest.json) records the repository, revision, file sizes, and hashes. Downloads support resuming partial transfers and verify completed files. RAFT is downloaded from the upstream checkpoint archive and checked against its SHA256. Rerun the same command after an interrupted download.

Verify all downloaded assets without accessing the network:

```bash
python scripts/download_model.py --verify-only
```

The resulting directories are:

```text
models/
├── VideoLLaMA3-7B/
│   ├── config.json
│   ├── model-00001-of-00004.safetensors
│   ├── model-00002-of-00004.safetensors
│   ├── model-00003-of-00004.safetensors
│   ├── model-00004-of-00004.safetensors
│   ├── model.safetensors.index.json
│   ├── download-manifest.json
│   └── ...                         # Tokenizer, processor, and modeling files
└── raft/
    └── raft-things.pth
```

Model weights are stored directly in `models/`. Extraction loads the pinned local snapshot with `trust_remote_code=True` and `local_files_only=True`.

### Dataset organization

Each dataset root contains two class directories: `0_real/` for real videos and `1_fake/` for AI-generated videos. Source-specific subdirectories are supported. Supported video extensions are `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.flv`, and `.wmv`.

```text
data/
├── train/                          # Source for train/validation/internal-test splitting
│   ├── 0_real/
│   │   ├── real_001.mp4
│   │   └── source_a/real_002.mp4
│   └── 1_fake/
│       ├── fake_001.mp4
│       └── source_b/fake_002.mp4
└── test/                           # Independent evaluation data
    ├── 0_real/
    │   └── heldout_real_001.mp4
    └── 1_fake/
        └── heldout_fake_001.mp4
```

The commands below explicitly select `data/train` and `data/test`. Set `--data-dir` to the root of each dataset. Keep source material independent between the training source and evaluation data. Relative paths identify videos in caches, features, split records, and predictions. Evaluation checks these identifiers against the training and validation split. Directory names are case-sensitive.

### Project structure

```text
.
├── README.md                       # Paper information and complete reproduction instructions
├── LICENSE                         # Project license
├── THIRD_PARTY_NOTICES.md           # Third-party source notices
├── REPRODUCTION_GUIDE.md            # Step-by-step reproduction guide
├── preprocess_svo.py                # Video-to-SVO entry point
├── extract_features.py              # SVO-to-feature dataset entry point
├── train.py                         # MLP training entry point
├── eval.py                          # Independent evaluation entry point
├── pyproject.toml                   # Package installation configuration
├── requirements.txt                # Pinned Python dependencies
├── scripts/
│   ├── install_env.sh               # Conda environment installation
│   ├── download_model.py            # Model download and integrity checks
│   ├── check_setup.py               # Dependency, GPU, and asset checks
│   └── export_source.py             # Source ZIP and directory export
├── src/sivt/                        # Pipeline implementation
├── Raft/                            # RAFT inference source and original license
├── tests/                           # Regression and GPU integration tests
├── assets/videollama3-manifest.json  # Pinned model download manifest
└── pic/framework.png                # SiVT framework figure
```

Model and dataset layouts are described above. Generated results are written under the selected run directory.

| Module | Function |
| --- | --- |
| `src/sivt/paths.py` | Project-relative data, model, cache, and output paths. |
| `src/sivt/video.py` | Video discovery, deterministic consecutive-frame selection, RGB decoding, SVO interleaving, and frame-continuity validation. |
| `src/sivt/flow.py` | Frozen RAFT inference, adjacent-pair batching, throughput reporting, and smaller-batch retries after CUDA OOM. |
| `src/sivt/preprocess.py` | Per-video preprocessing, video sharding across GPU workers, and atomic SVO cache writes. |
| `src/sivt/alignment.py` | Timestamp/comma alignment, textual query construction, and visual placeholder preparation. |
| `src/sivt/encoding.py` | Vision-encoder microbatching followed by construction of one complete language-model input. |
| `src/sivt/placement.py` | Assignment of intact decoder blocks to the selected GPUs. |
| `src/sivt/features.py` | Frozen model loading, final-token feature extraction, replica groups, resumable per-video caches, and sorted feature aggregation. |
| `src/sivt/devices.py` | Device parsing, validation, model-replica groups, and optional classifier DataParallel. |
| `src/sivt/workers.py` | Spawn worker management and termination of peer workers if a worker fails. |
| `src/sivt/classifier.py` | Two-hidden-layer MLP returning authenticity logits. |
| `src/sivt/training.py` | Stratified splits, training-set standardization, classifier optimization, validation selection, and evaluation. |
| `Raft/core/{raft,corr,extractor,update}.py` | RAFT network, correlation, feature encoders, and recurrent flow updates. |
| `Raft/core/utils/{utils,flow_viz}.py` | Padding, sampling, and RGB optical-flow visualization. |

Relative CLI paths are resolved from the project root. All entry points accept `--help`.

### Video processing and model configuration

Each video contributes **one window of at most 512 consecutive original frames**. Videos shorter than 512 frames use all their frames without padding or repeated frames. The window start is determined by the seed and a stable hash of the relative video path. Frame indices increase by exactly one. Both SVO construction and MLLM extraction process this same complete window.

| Component | Configuration |
| --- | --- |
| RGB cache | Up to 512 consecutive frames, resized to 224 × 224. |
| Optical flow | RAFT-things, FP32, 20 recurrent iterations, all T−1 adjacent frame pairs. |
| SVO | `f1, o1, f2, o2, ..., fT`, giving 2T−1 visual elements. |
| Syntactic alignment | Original-video timestamps grouped by integer seconds, `[T:Ns]` markers, comma separators, and a newline before the textual query. |
| Backbone | Frozen VideoLLaMA3-7B, BF16, SDPA, temporal token compression disabled. |
| Vision batching | Default 8 visual elements per vision-encoder forward; all embeddings retain their original order. |
| Decoder | One forward over the complete window, without truncation, temporal pooling, or KV caching. |
| Feature | Last valid token of the final hidden layer, 3584 dimensions, saved in FP32. |
| Classifier | `3584 → 512 → 512 → 1`; BatchNorm, ReLU, and Dropout after each hidden linear layer; 2,100,737 trainable parameters. |

The authenticity query is:

```text
Can you tell me the authenticity of this video clip (Real or AI-generated)?
```

For 512 frames, the SVO sequence contains 1023 visual elements. The pinned processor uses a visual token budget of 16384, spatial merge size 2, and a minimum of 16 tokens per element. At this sequence length it produces 16368 visual tokens with approximately 112 × 112 pixels per processed element. The cached RGB resolution remains 224 × 224. The combined visual/text input must fit the 32768-token context; extraction raises an error if it exceeds this limit.

### Three-gpu reproduction

**1. Select devices and create a run directory.**

The example uses physical GPUs 0, 1, and 2. Change `CUDA_VISIBLE_DEVICES` to select other available GPUs. Subsequent `cuda:N` arguments refer to the logical indices after this selection. Keep `SIVT_RUN` set to the same directory throughout the following steps.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
mkdir -p outputs
export SIVT_RUN="$(mktemp -d outputs/reproduce-c512-XXXXXX)"
```

**2. Check the environment and assets.**

```bash
python scripts/check_setup.py --data-dir data/train
```

**3. Construct training-source SVO caches.**

```bash
python -u preprocess_svo.py \
  --data-dir data/train \
  --output-dir "$SIVT_RUN/train/svo" \
  --raft-weights models/raft/raft-things.pth \
  --devices cuda:0 cuda:1 cuda:2 \
  --num-frames 512 \
  --frame-size 224 \
  --iters 20 \
  --flow-batch-size 64 \
  --seed 42
```

One RAFT worker is started per selected GPU. Workers process disjoint video shards. Every adjacent frame pair is preserved within each video. No `torchrun` command is needed.

**4. Build the training-source feature dataset.**

```bash
python -u extract_features.py \
  --svo-dir "$SIVT_RUN/train/svo" \
  --model-dir models/VideoLLaMA3-7B \
  --output "$SIVT_RUN/train/features.npz" \
  --devices cuda:0 cuda:1 cuda:2 \
  --gpus-per-model 3 \
  --dtype bfloat16 \
  --attention sdpa \
  --vision-batch-size 8
```

This loads one model across all three GPUs. The vision encoder and input embeddings reside on the first GPU, with decoder blocks distributed across the selected devices. Visual microbatching controls vision-encoder memory use; it preserves a single decoder context for the complete video window.

**5. Train the classifier.**

```bash
python -u train.py \
  --features "$SIVT_RUN/train/features.npz" \
  --output-dir "$SIVT_RUN/train/classifier" \
  --devices cuda:0 cuda:1 cuda:2 \
  --hidden-dims 512 512 \
  --dropout 0.4 \
  --epochs 25 \
  --batch-size 96 \
  --lr 1e-4 \
  --weight-decay 1e-5 \
  --patience 8 \
  --validation-fraction 0.075 \
  --test-fraction 0.075 \
  --seed 42
```

Training uses stratified 85%/7.5%/7.5% splits. The standardizer is fitted only on training features and is saved with the classifier. Optimization uses AdamW and BCEWithLogitsLoss with `pos_weight=n_real/n_fake`; validation AUC controls learning-rate scheduling, early stopping, and checkpoint selection. The best validation checkpoint is evaluated on the internal test set at a classification threshold of 0.5.

The CLI default batch size is 64. The three-GPU command uses 96 so that it is divisible by the device count. Multi-GPU training requires at least two samples per GPU in a full batch. Residual batches that cannot be distributed safely are processed on the primary GPU, retaining every sample. Both classes must be represented in each split; for smaller datasets, adjust `--validation-fraction` and `--test-fraction`, for example to `0.2` each.

**6. Construct SVO caches for the independent test set.**

```bash
python -u preprocess_svo.py \
  --data-dir data/test \
  --output-dir "$SIVT_RUN/test/svo" \
  --raft-weights models/raft/raft-things.pth \
  --devices cuda:0 cuda:1 cuda:2 \
  --num-frames 512 \
  --frame-size 224 \
  --iters 20 \
  --flow-batch-size 64 \
  --seed 42
```

**7. Extract independent-test features.**

```bash
python -u extract_features.py \
  --svo-dir "$SIVT_RUN/test/svo" \
  --model-dir models/VideoLLaMA3-7B \
  --output "$SIVT_RUN/test/features.npz" \
  --devices cuda:0 cuda:1 cuda:2 \
  --gpus-per-model 3 \
  --dtype bfloat16 \
  --attention sdpa \
  --vision-batch-size 8
```

Use the same preprocessing, model revision, precision, attention, vision batching, and alignment settings as for the training source.

**8. Evaluate the trained classifier.**

```bash
python -u eval.py \
  --features "$SIVT_RUN/test/features.npz" \
  --checkpoint "$SIVT_RUN/train/classifier/best.pt" \
  --output "$SIVT_RUN/test/evaluation.json" \
  --devices cuda:0 cuda:1 cuda:2 \
  --batch-size 96
```

Evaluation loads the saved classifier architecture and training-set standardizer. The external test set is used only for evaluation. Both real and fake samples are required to compute ROC-AUC. The output includes Accuracy, ROC-AUC, sample count, and the fake probability for each video.

### Other GPU configurations

All computational entry points support `--devices`, accepting either spaces or commas between device names. `--device` supplies a single-device fallback; `--devices` takes precedence when both are provided.

| Stage / configuration | Arguments | Behavior |
| --- | --- | --- |
| Single-GPU SVO | `--devices cuda:0` | One RAFT worker. |
| Multi-GPU SVO | `--devices cuda:0 cuda:1 cuda:2` | One worker per GPU, different videos per worker. |
| Single-GPU MLLM | `--devices cuda:0` | One complete model on the selected GPU. |
| Two-GPU MLLM | `--devices cuda:0 cuda:1 --gpus-per-model 2` | One model across two GPUs. |
| Three-GPU MLLM | `--devices cuda:0 cuda:1 cuda:2 --gpus-per-model 3` | One model across three GPUs. |
| One MLLM replica per GPU | `--devices cuda:0 cuda:1 --gpus-per-model 1` | Independent models process different videos concurrently. |
| Four GPUs, two model replicas | `--devices cuda:0 cuda:1 cuda:2 cuda:3 --gpus-per-model 2` | Two replicas, each spanning two GPUs. |
| Multi-GPU MLP | `--devices cuda:0 cuda:1 cuda:2 --batch-size 96` | DataParallel training or evaluation. |

For MLLM extraction, `--gpus-per-model` defaults to all selected devices and must divide their count. Each replica group needs enough memory for its model, vision encoder, and complete decoder context. Model sharding distributes memory use; multiple replicas additionally process different videos concurrently. The classifier uses portable checkpoints without DataParallel's `module.` prefix.

### Configurable parameters

| Parameter | Default | Purpose |
| --- | --- | --- |
| `--data-dir` | `datasets` | Video root containing both class directories. |
| `--num-frames` | `512` | Maximum length of a consecutive original-frame window. |
| `--frame-size` | `224` | RGB cache side length. |
| `--iters` | `20` | RAFT recurrent iterations. |
| `--flow-batch-size` | `32` | Adjacent frame pairs per RAFT forward; examples use 64. |
| `--workers` | Number of selected SVO devices | Optional explicit worker count; must match the device count. |
| `--gpus-per-model` | Number of selected MLLM devices | GPUs assigned to each model replica. |
| `--vision-batch-size` | `8` | Visual elements per vision-encoder microbatch. |
| `--dtype` | `auto` | Backbone precision; examples explicitly use `bfloat16`. |
| `--attention` | `sdpa` | Attention backend: `sdpa`, `eager`, or separately installed `flash_attention_2`. |
| `--hidden-dims` | `512 512` | MLP hidden widths. |
| `--dropout` | `0.4` | MLP dropout probability. |
| `--epochs` | `25` | Maximum classifier epochs. |
| `--batch-size` | `64` | Global classifier batch size; three-GPU examples use 96. |
| `--lr` | `1e-4` | Initial AdamW learning rate. |
| `--weight-decay` | `1e-5` | AdamW weight decay. |
| `--patience` | `8` | Early stopping patience. |
| `--validation-fraction` | `0.075` | Validation fraction of the training-source archive. |
| `--test-fraction` | `0.075` | Internal test fraction of that archive. |
| `--seed` | `42` | Reproducible frame selection and classifier splitting/training. |
| `--limit` | All videos | Process a prefix of videos for a preprocessing/extraction check. |
| `--no-svo` | Disabled | Frame-only ablation, omitting optical-flow elements during extraction. |
| `--no-alignment` | Disabled | Ablation omitting timestamp/comma alignment text. |

Changing frame sampling, resolution, RAFT iterations, or the sampling seed requires a new SVO directory and new features. Changing model, precision, attention, vision batching, or ablation settings requires new features with matching settings for training and evaluation. MLP architecture and optimization changes require only a new classifier run. Device groups and RAFT batch size can be adjusted while reusing compatible completed caches.

### Outputs and resuming interrupted extraction

```text
$SIVT_RUN/
├── train/
│   ├── svo/                         # Per-video images, timestamps, labels, and original frame indices
│   ├── features.cache/              # Resumable per-video feature files
│   ├── features.npz                 # [N,3584] representations, labels, filenames, and settings
│   ├── features.trace.json          # Input text, visual/token counts, grids, and selected frame indices
│   ├── features.device-map.json     # Replica groups and module placement
│   └── classifier/
│       ├── best.pt                  # Weights, architecture, standardizer, arguments, and split provenance
│       ├── split.json               # Split filenames and feature archive hash
│       └── metrics.json             # Training history and internal test metrics
└── test/
    ├── svo/
    ├── features.cache/
    ├── features.npz
    ├── features.trace.json
    ├── features.device-map.json
    └── evaluation.json
```

SVO files are saved atomically after each video. Rerunning the same preprocessing command skips compatible caches. Source size/modification time and preprocessing settings are checked; changed inputs require a new output directory.

Feature extraction writes each completed video to `features.cache/` before aggregating the final archive. After interruption, rerun the same command to reuse completed features. Changing GPU groups does not invalidate these per-video caches. Final rows are sorted by relative video name so that worker completion order does not change split membership. An existing final feature archive or `best.pt` is protected from overwriting; use a new output path for a new experiment.

Inspect `features.trace.json` to check consecutive frame indices, complete visual coverage, and token counts. Frame indices must differ by one, and a T-frame SVO must contain 2T−1 visual elements. Configuration, model revision, split filenames, and metrics are retained with each run.

### Tests

Run the regression suite in the activated environment, with the intended GPUs visible:

```bash
python -m unittest discover -s tests -v
```

| Test file | Coverage |
| --- | --- |
| `tests/test_pipeline.py` | Consecutive frames, RGB handling, timestamp alignment, classifier structure/training, and RAFT inference. |
| `tests/test_flow_batching.py` | Batched flow consistency and OOM retry without dropped/reordered pairs. |
| `tests/test_placement.py` | Decoder placement and complete coverage of the 7B weight inventory. |
| `tests/test_multigpu.py` | Spawn sharding, cache reuse, portable checkpoints, two-GPU RAFT, and classifier DataParallel. |
| `tests/test_upstream_integration.py` | Official processor, full-context encoding, multi-GPU numerical checks, and spawned feature replicas using small random models. |
| `tests/test_release.py` | File hash verification, deterministic export, directory/ZIP consistency, and exclusion of research data. |

Tests requiring unavailable model assets or GPU counts are skipped. GPU placement tests use small random models and matching FP32 reference settings; production feature extraction uses the precision requested by `--dtype`.

## 🔗 Acknowledgement

We sincerely thank the following open-source projects for their great contributions to the community:
* [VideoLLaMA3](https://github.com/DAMO-NLP-SG/VideoLLaMA3) - For advanced video-language modeling.
* [MM-Det](https://github.com/SparkleXFantasy/MM-Det) - For providing the DVF datasets.

## 📜 License

The license of the code can be found in the [LICENSE](LICENSE) file.

## 📧 Contact

If you have any questions or are interested in our work, please feel free to contact:
- **Junjie She**: [junjieshe@stu.scu.edu.cn](mailto:junjieshe@stu.scu.edu.cn)
