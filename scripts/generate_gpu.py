#!/usr/bin/env python3
"""Run the Qwen-Image-Edit Lightning recipe on one authorized query crop."""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TARGET = "the primary pedestrian centered in the original person crop"


def render_prompt(template, condition_id, scene_class):
    rendered = template.replace("{target_person}", TARGET)
    if condition_id not in ("B2", "B3"):
        return rendered
    if scene_class not in ("indoor", "outdoor"):
        raise ValueError("B2/B3 require --scene indoor or --scene outdoor")
    opposite = "outdoor" if scene_class == "indoor" else "indoor"
    suffix = rendered[rendered.index(" Preserve the identity"):]
    if condition_id == "B2":
        setting = {"indoor": "a different indoor public lobby or corridor",
                   "outdoor": "a different daytime outdoor pedestrian street"}[scene_class]
        body = (f"Edit only the background behind {TARGET}. The original source background is {scene_class}. "
                f"Replace the background layout, structures and objects with a different {scene_class}-only "
                f"public setting: {setting}. Preserve the original exposure, light color and light direction "
                "on the person. Keep the person and their clothing unchanged.")
    else:
        setting = {"indoor": "a bright public indoor corridor",
                   "outdoor": "a daytime urban outdoor pedestrian street"}[opposite]
        body = (f"Edit only the background behind {TARGET}. The original source background is {scene_class}; "
                f"the target background is {opposite}. Replace the background with {setting}. "
                "Make a complete scene-category change. Preserve the original exposure, light color and "
                "light direction on the person. Keep the person and their clothing unchanged.")
    return body + suffix


def build_pipeline(config):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPipeline
    from huggingface_hub import hf_hub_download, snapshot_download

    lora = config["lora"]
    adapter = Path(hf_hub_download(lora["repo_id"], lora["filename"], revision=lora["revision"]))
    with adapter.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    if adapter.stat().st_size != lora["file_bytes"] or checksum != lora["sha256"]:
        raise ValueError("Lightning adapter does not match the pinned file")
    base = snapshot_download(config["base_model_id"], revision=config["base_model_revision"])
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler_config"])
    pipeline = QwenImageEditPipeline.from_pretrained(
        base, scheduler=scheduler, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.load_lora_weights(str(adapter.parent), weight_name=adapter.name,
                               adapter_name=lora["adapter_name"], local_files_only=True, use_safetensors=True)
    pipeline.set_adapters([lora["adapter_name"]], adapter_weights=[lora["scale"]])
    pipeline.vae.enable_tiling()
    return pipeline


def configure_offload(pipeline, strategy):
    import torch
    from accelerate import cpu_offload

    if strategy == "sequential":
        pipeline.enable_sequential_cpu_offload(gpu_id=0)
        return
    target = torch.device("cuda:0")
    pipeline._offload_gpu_id = 0
    pipeline._offload_device = target
    for module in (pipeline.text_encoder, pipeline.vae):
        cpu_offload(module, target, offload_buffers=bool(module._parameters))
    pipeline.transformer.enable_group_offload(
        onload_device=target, offload_device=torch.device("cpu"), offload_type="block_level",
        num_blocks_per_group=1, non_blocking=True, use_stream=True, record_stream=False,
        low_cpu_mem_usage=True,
    )


def main():
    config = json.loads((HERE / "generation_config.json").read_text())
    templates = {row["id"]: row["prompt"] for row in json.loads((HERE / "prompts.json").read_text())["prompts"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output-dir", type=Path, help="A new directory")
    parser.add_argument("--scene", choices=("indoor", "outdoor"))
    parser.add_argument("--conditions", nargs="+", choices=tuple(templates),
                        default=[key for key in templates if key != "G0"])
    parser.add_argument("--offload", choices=("group_stream", "sequential"), default=config["offload_strategy"])
    parser.add_argument("--print-prompts", action="store_true", help="Preview rendered prompts without loading weights")
    args = parser.parse_args()
    try:
        prompts = {key: render_prompt(templates[key], key, args.scene) for key in args.conditions}
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_prompts:
        print(json.dumps(prompts, indent=2))
        return
    if args.image is None or args.output_dir is None:
        parser.error("--image and --output-dir are required for generation")
    if args.output_dir.exists():
        parser.error("--output-dir must not already exist")

    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        parser.error("GPU generation requires a CUDA device")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    pipeline = build_pipeline(config)
    configure_offload(pipeline, args.offload)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = args.output_dir / "raw"
    raw_dir.mkdir()
    parameters = config["parameters"]
    for key, prompt in prompts.items():
        with torch.inference_mode():
            result = pipeline(
                image=image, prompt=prompt, generator=torch.manual_seed(parameters["seed"]),
                true_cfg_scale=parameters["true_cfg_scale"], negative_prompt=parameters["negative_prompt"],
                num_inference_steps=parameters["num_inference_steps"],
            ).images[0]
        if result.mode != "RGB":
            raise ValueError(f"Expected an RGB image for {key}, got {result.mode}")
        result.save(raw_dir / f"{key}.png")
        result.resize(tuple(parameters["canonical_canvas_wh"]), Image.Resampling.LANCZOS).save(
            args.output_dir / f"{key}.png"
        )


if __name__ == "__main__":
    main()
