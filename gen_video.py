#!/usr/bin/env python3
"""Generate one clip from the local MiniMax-H3 weights. No network API."""

import argparse
import json
import os

DEFAULT_MODEL = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "MiniMax-H3")
)


def frames_for(seconds):
    raw = max(1, round(seconds * 24))
    count = 17 * ((max(raw, 5) - 5 + 16) // 17) + 5
    duration = count / 24
    if duration < 5 or duration > 15:
        raise SystemExit("时长要在 5 到 15 秒之间")
    return count


MARKERS = (
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "scheduler_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
)
REQUIRED = (
    "text_encoder",
    "tokenizer",
    "processor",
    "vae",
    "audio_vae",
    "transformer",
    "scheduler",
    "audio_scheduler",
)


def folder_ok(path):
    return os.path.isdir(path) and any(
        os.path.isfile(os.path.join(path, name)) for name in MARKERS
    )


def locate(model, subfolder):
    names = [subfolder or ""]
    if subfolder == "vae":
        names.append("visual_vae")
    bases = (model, os.path.join(model, "FL2VA"), os.path.join(model, "Ref2VA"))
    for base in bases:
        for name in names:
            folder = base if not name else os.path.join(base, name)
            if folder_ok(folder):
                return base, name or None
    return None


def point_local(pipe, model):
    missing = []
    for name, spec in pipe._component_specs.items():
        if getattr(spec, "default_creation_method", "") != "from_pretrained":
            continue
        found = locate(model, spec.subfolder)
        if found is None:
            if name in REQUIRED:
                missing.append(name)
            continue
        base, sub = found
        spec.pretrained_model_name_or_path = base
        spec.subfolder = sub
        print(name, os.path.join(base, sub) if sub else base, flush=True)
    if missing:
        names = ", ".join(sorted(entry for entry in os.listdir(model) if not entry.startswith(".")))
        raise SystemExit(f"本地权重里没有: {', '.join(missing)}\n{model} 下有: {names}")


def prepare_index(model):
    modular = os.path.join(model, "modular_model_index.json")
    index = os.path.join(model, "model_index.json")
    if os.path.isfile(modular):
        return
    if not os.path.isfile(index):
        fl2va = os.path.join(model, "FL2VA", "model_index.json")
        if os.path.isfile(fl2va):
            raise SystemExit(
                "这个目录只有原始 FL2VA 权重，没有 diffusers 要的 modular_model_index.json。"
            )
        raise SystemExit(f"{model} 里没有 model_index.json")
    with open(index, encoding="utf-8") as handle:
        data = json.load(handle)
    if "_blocks_class_name" not in data:
        raise SystemExit(
            "model_index.json 不是 MiniMax-H3 的 modular 索引，_class_name="
            + str(data.get("_class_name"))
        )
    os.symlink("model_index.json", modular)


def main():
    parser = argparse.ArgumentParser(description="Generate one clip with local MiniMax-H3")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--first-frame")
    parser.add_argument("--last-frame")
    parser.add_argument("--out", default="out/clip.mp4")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=os.environ.get("MINIMAX_H3_PATH", DEFAULT_MODEL))
    args = parser.parse_args()

    if not os.path.isdir(args.model):
        raise SystemExit(f"找不到本地模型目录 {args.model}")
    for path in (args.first_frame, args.last_frame):
        if path and not os.path.isfile(path):
            raise SystemExit(f"找不到图片 {path}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    prepare_index(args.model)
    import torch
    from diffusers import ComponentsManager, ModularPipeline
    from diffusers.utils import load_image
    from diffusers.utils.export_utils import encode_video

    prompt = args.prompt
    if not any(word in prompt.lower() for word in ("camera", "镜头", "机位")):
        prompt = prompt.rstrip() + " The camera stays fixed."

    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device="cuda")
    pipe = ModularPipeline.from_pretrained(
        args.model, components_manager=manager, local_files_only=True
    )
    point_local(pipe, os.path.abspath(args.model))
    pipe.load_components(workflow="fl2va", dtype=torch.bfloat16, local_files_only=True)
    blank = [name for name in ("text_encoder", "transformer", "vae") if getattr(pipe, name, None) is None]
    if blank:
        raise SystemExit("组件没有从本地载入: " + ", ".join(blank))

    call = {
        "prompt": prompt,
        "num_frames": frames_for(args.seconds),
        "height": args.height,
        "width": args.width,
        "generator": torch.Generator().manual_seed(args.seed),
        "output": ["videos", "audio", "sampling_rate"],
    }
    if args.first_frame:
        call["image"] = load_image(args.first_frame)
    if args.last_frame:
        call["last_image"] = load_image(args.last_frame)

    print(f"model {args.model}", flush=True)
    results = pipe(**call)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    encode_video(
        results["videos"][0],
        fps=24,
        output_path=args.out,
        audio=results["audio"][0],
        audio_sample_rate=results["sampling_rate"],
    )
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
