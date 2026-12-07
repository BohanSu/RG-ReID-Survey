# RG-ReID-Survey

RG-ReID-Survey studies how person re-identification (Re-ID) models handle appearance changes, from short-term changes in pose and visibility to long-term changes in clothing. The survey organizes prior work around two questions: how well a model handles variations it has seen during training, and how well it generalizes to unseen conditions.

This repository currently releases the generation scripts, prompts, and model configuration for **AVReID1000**, the survey's benchmark for evaluating retrieval under controlled appearance changes.

**Companion paper:** *From Short-Term to Long-Term Appearance Variations: Robust and Generalizable Person Re-Identification*.

## AVReID1000

The benchmark uses 1,000 identities from the official MSMT17 V2 test split. Each identity has one original query, 15 edited queries, and two real alternative frames for pose. Each edit starts independently from the original crop.

| Appearance factor | Condition IDs | What changes |
| --- | --- | --- |
| Background | `B1`, `B2`, `B3` | Change surface details; change the layout within the same scene category; switch between indoor and outdoor scenes. |
| Clothing | `C1`, `C2`, `C3` | Change the upper garment color; change its color and add a red-and-white checked pattern; replace the upper and lower garments. |
| Occlusion | `O1`, `O2`, `O3` | Mask 10%, 25%, or 40% of the crop area with a gray rectangle. |
| Resolution | `R1`, `R2`, `R3` | Downsample to 70%, 40%, or 20% of the original width and height, then resize back. |
| Illumination | `I1`, `I2`, `I3` | Reduce exposure by 0.5, 1.0, or 1.5 EV. |
| Pose | Two real frames | Use alternative frames of the same identity. These are selected from the source data. |

The paper reports mAP and Rank-1 for individual conditions. It also reports **All-Variation Retrieval Rate (AVR@K)**: the percentage of query groups for which every retrieval returns a correct match in the top *K*. Each group includes one query per appearance factor and the original query evaluated against both galleries specified in the paper.

## Generate variants

Clone the repository and run the commands below from its root. Use Python 3.11 or later and a person crop you have permission to process. Use a new output directory for each run.

```sh
git clone https://github.com/BohanSu/RG-ReID-Survey.git
cd RG-ReID-Survey
```

### CPU: occlusion, resolution, and illumination

```sh
python -m pip install -r requirements-cpu.txt
python scripts/generate_cpu.py --image /path/to/query.jpg \
  --output-dir outputs/query_cpu
```

The script writes nine RGB PNGs at 256 x 768 pixels (width x height). Resolution and exposure changes start from the native input before resizing to the common canvas.

### GPU: background and clothing

Use a CUDA-enabled NVIDIA GPU with BF16 support, sufficient host memory for offloading, and disk space for the model cache. Install matching [CUDA builds of PyTorch and TorchVision](https://pytorch.org/get-started/previous-versions/#v2100) for your system, then run:

```sh
python -m pip install -r requirements-gpu.txt
python scripts/generate_gpu.py --image /path/to/query.jpg --scene outdoor \
  --output-dir outputs/query_gpu
```

Set `--scene` to `indoor` or `outdoor` according to the original crop. This label is required for `B2` and `B3`. Use `--conditions B1 C1 C2 C3` to run only the edits that do not require a scene label. To preview the six prompts without downloading model weights or using a GPU, run `python scripts/generate_gpu.py --scene outdoor --print-prompts`.

The runner downloads the pinned revisions of [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and its [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning). It saves native output under `raw/` and resized 256 x 768 PNGs in the output directory. See [the prompt templates](scripts/prompts.json) and [the generation settings](scripts/generation_config.json) for the exact inputs. GPU results may vary across hardware and software environments.

## Release scope

The scripts apply the 15 edit recipes to a supplied crop. Reconstructing the exact evaluation set also requires the frozen query and pose selections, scene labels, gallery lists, and review of face anonymization. Check that the generated outputs preserve the source's face masking before using them in evaluation.

Obtain MSMT17 from its [official dataset page](https://www.pkuvmc.com/dataset/dataset.html) under the [MSMT17 release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf). The dataset, generated images, and model weights are not included.

**Source dataset citation:** Longhui Wei, Shiliang Zhang, Wen Gao, and Qi Tian. [Person Transfer GAN to Bridge Domain Gap for Person Re-Identification](https://openaccess.thecvf.com/content_cvpr_2018/html/Wei_Person_Transfer_GAN_CVPR_2018_paper.html). CVPR, 2018.
