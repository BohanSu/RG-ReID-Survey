# From Short-Term to Long-Term Appearance Variations: Robust and Generalizable Person Re-Identification

This is the companion repository for the survey *From Short-Term to Long-Term Appearance Variations: Robust and Generalizable Person Re-Identification*.

## AVReID1000 generation scripts

AVReID1000 evaluates person re-identification across appearance variations using 1,000 query identities from the official MSMT17 V2 test split. This repository provides the image generation recipes used to create its edited query variants.

## Conditions

Each edit starts from the same original query crop. The three levels within a factor are generated independently.

| Factor | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- |
| Background | Change surface details | Change the layout within the same scene category | Switch between indoor and outdoor scenes |
| Clothing | Change the upper garment color | Add a red-and-white checked pattern to the upper garment | Change the upper and lower garments |
| Occlusion | Erase 10% of the crop area | 25% | 40% |
| Resolution | Reduce each dimension to 70% and restore | 40% | 20% |
| Illumination | Reduce exposure by 0.5 EV | 1.0 EV | 1.5 EV |

Background and clothing levels describe the requested edits. Occlusion percentages refer to the target rectangle area relative to the entire crop. Pose, the sixth factor, uses two additional real frames of the same identity and is outside the generation scripts.

## Run the scripts

Use Python 3.11 or later and a person crop you have permission to process. Each command writes to a new output directory.

**CPU: occlusion, resolution, and illumination**

```sh
python -m pip install -r requirements-cpu.txt
python scripts/generate_cpu.py --image /path/to/query.jpg --output-dir outputs/query_cpu
```

This writes nine RGB PNGs at 256 x 768. Resolution reduction and exposure adjustments start from the native input before resizing to the common output canvas.

**GPU: background and clothing**

Use a CUDA-enabled NVIDIA GPU with BF16 support, sufficient host memory for offloading, and disk space for the model cache. Install matching [CUDA builds of PyTorch and TorchVision](https://pytorch.org/get-started/previous-versions/#v2100) for your system, then install the remaining dependencies:

```sh
python -m pip install -r requirements-gpu.txt
python scripts/generate_gpu.py --scene outdoor --print-prompts
python scripts/generate_gpu.py --image /path/to/query.jpg --scene outdoor \
  --output-dir outputs/query_gpu
```

Set `--scene` from the **original** crop. It is required for B2 and B3. Use `--conditions B1 C1 C2 C3` to run levels that do not require a scene label. The runner downloads the pinned revisions of [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and its [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning), saves the native results under `raw/`, and exports the resized images alongside that directory. Prompt preview needs neither a model nor a GPU.

## Release scope

This repository contains source code, prompts, and model configuration. The scripts reproduce the edit recipes on user-supplied crops. Reconstructing the exact evaluation set also requires the frozen source and pose selections, scene labels, gallery protocol, and face anonymization review. GPU output may vary across software and hardware environments. Inspect output images for preservation of source anonymization before using them in evaluation.

Obtain MSMT17 from its [official dataset page](https://www.pkuvmc.com/dataset/dataset.html) under the [MSMT17 release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf). The dataset, generated images, and model weights are not included.

**Source dataset citation:** Longhui Wei, Shiliang Zhang, Wen Gao, and Qi Tian. [Person Transfer GAN to Bridge Domain Gap for Person Re-Identification](https://openaccess.thecvf.com/content_cvpr_2018/html/Wei_Person_Transfer_GAN_CVPR_2018_paper.html). CVPR, 2018.
