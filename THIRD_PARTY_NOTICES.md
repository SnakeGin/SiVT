# Third-party Notices

SiVT's own code is distributed under the [Apache License 2.0](LICENSE).
The third-party source and downloaded assets below retain their upstream terms.

## RAFT

`Raft/` contains the inference subset of [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT).
The original BSD 3-Clause license is retained in [Raft/LICENSE](Raft/LICENSE).
Package imports are adapted and intermediate flow upsampling is avoided during inference;
the recurrent updates and final prediction remain unchanged. [Raft/core/utils/flow_viz.py](Raft/core/utils/flow_viz.py)
retains its original optical-flow visualization attribution and license header.
The optional custom CUDA correlation extension and RAFT training/data-loading code are not included.

[scripts/download_model.py](scripts/download_model.py) downloads RAFT's official
`raft-things.pth` checkpoint using the URL from the upstream `download_models.sh`,
then checks its SHA256. The checkpoint is downloaded separately into the local `models/` directory.

## VideoLLaMA3

VideoLLaMA3 weights, tokenizer, processor and remote modeling code are downloaded from
[DAMO-NLP-SG/VideoLLaMA3-7B](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-7B).
The repository revision and individual file hashes are pinned in
[assets/videollama3-manifest.json](assets/videollama3-manifest.json).
These assets are downloaded separately into the local `models/` directory.
Consult the upstream model repository for the terms that apply to them.
