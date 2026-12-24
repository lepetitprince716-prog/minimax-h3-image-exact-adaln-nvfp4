# MiniMax-H3-Image Exact-adaLN NVFP4

A 12.6 GB version of [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (33.1B parameters) for ComfyUI. The original image model is 66.28 GB. This one fits on 16 GB RTX 50-series cards and needs no custom nodes or ComfyUI patches.

Governed by the [MiniMax-H3-Image Community License Agreement](LICENSE-MODEL.md) (Section I.5 excludes the EU, the UK, the Republic of Korea and the USA). Scripts and workflows in this repository are MIT-licensed. Not an official MiniMax release.

**Download weights:** [Hugging Face (`kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4`)](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4) and [Civitai (`3057968`)](https://civitai.com/models/3057968/minimax-h3-image-exact-adaln-nvfp4). This repository has the build scripts and ComfyUI workflows.

![Sample 01](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/01-alpine-knight-sunrise.jpg)

## Use it in ComfyUI

1. Put `minimax_h3_image_exact_adaln_nvfp4.safetensors` in `ComfyUI/models/diffusion_models/`.
2. Put the text encoder `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` in `ComfyUI/models/text_encoders/`. You can use the 51.5 GB `qwen3vl_32b_minimax_h3_bf16.safetensors` instead: select it in the `CLIPLoader` node and start ComfyUI with `--bf16-text-enc`, because ComfyUI loads this encoder as `fp16` by default.
3. Put `minimax_h3_image_vae_fp32.safetensors` (from `MiniMaxAI/MiniMax-H3-Image/vae`) in `ComfyUI/models/vae/` and start ComfyUI with `--fp32-vae`. `minimax_h3_image_vae_fp16.safetensors` also works if you select it in the `VAELoader` node.
4. Load [`workflows/minimax-h3-image-exact-adaln-nvfp4-t2i.json`](workflows/minimax-h3-image-exact-adaln-nvfp4-t2i.json) (text to image) or [`workflows/minimax-h3-image-exact-adaln-nvfp4-edit.json`](workflows/minimax-h3-image-exact-adaln-nvfp4-edit.json) (editing a reference image).

If you build your own workflow, keep the `ManualSigmas` node. The model expects exactly these values, and ComfyUI's `simple` scheduler with 6 steps misses them by up to `8.7e-4`:

```text
1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0
```

## Speed, memory and quality

6 steps on a 4 MP image, in ComfyUI `0.45.0` with `comfy-kitchen 0.2.41`, PyTorch `2.13.0+cu130` and `--bf16-text-enc --fp32-vae`:

| Version | File size | Peak VRAM, text to image | Peak VRAM, two reference images | Time, text to image | Time, two reference images |
|---|---|---|---|---|---|
| Before quantization (BF16) | `40.30 GB` | `38.11 GiB` | `40.78 GiB` | `15.02 s` | `30.38 s` |
| **This release (NVFP4)** | **`12.61 GB`** | **`12.34 GiB`** | **`14.00 GiB`** | **`10.55 s`** | **`20.97 s`** |

Peak VRAM and time are for the image model alone. The BF16 row needs more than 40 GiB, so these runs used a larger GPU than the 16 GB cards named above; expect other times on those. On a 16 GB card, ComfyUI has to unload the text encoder before sampling. Older GPUs can load the file too, but without the NVFP4 speedup.

With the same seed, the NVFP4 image differs visibly from the BF16 one (PSNR about 13.4 dB for text to image, 15.1 dB with two reference images). Small CJK and Latin text stays sharp.

![BF16 (left) and NVFP4 (right)](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/ab-bf16-vs-nvfp4.jpg)

| | | |
|---|---|---|
| ![](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/02-vermilion-lantern-rain.jpg) | ![](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/03-conservatory-astrolabe.jpg) | ![](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/04-winter-terrace-tea.jpg) |
| ![](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/05-autumn-gorge-viaduct.jpg) | ![](https://huggingface.co/kefallrain/MiniMax-H3-Image-Exact-adaLN-NVFP4/resolve/main/samples/06-basalt-coastal-lighthouse.jpg) | |

## What was changed

**Timestep layers.** Each of the 50 transformer blocks has an adaLN layer whose output depends only on the timestep. Together they take 26.0 GB (39% of the image model). The model uses only 7 fixed timesteps: 6 for the image and one (`t = 0.999`) for reference images. Their outputs are stored in a 136 MB table, in the curve format that ComfyUI already reads. The table returns the official BF16 values exactly at all 7 timesteps. In Comfy-Org's pruned checkpoint, which approximates the same layers with a curve, 13 to 15% of the values differ.

**Quantization.** The 200 large linear layers of the blocks (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`) are stored in NVFP4 with ComfyUI's own `comfy-kitchen`. The table, the input embedders, the output heads and all norm layers keep their original precision.

| File | Bytes | SHA-256 |
|---|---|---|
| `minimax_h3_image_exact_adaln_nvfp4.safetensors` | `12,605,496,924` | `e5a9122b14dc31ab4da67b1a7513041afb3ced7d31dd81f501c1aa16b958aa2a` |

## Build it yourself

You need the official [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) checkpoint and `minimax_h3_image_pruned_bf16.safetensors` from [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image). The scripts need Python with `numpy`, `torch` and `safetensors`; step 3 also needs `comfy-kitchen` and an NVIDIA GPU.

```bash
# 1. Compute the official adaLN outputs at the 7 timesteps. Also writes build/adaln_report.json,
#    the error of the Comfy-Org curve
python3 tools/adaln_exact.py \
  --official-dir /path/to/MiniMaxAI/MiniMax-H3-Image \
  --comfy-pruned /path/to/minimax_h3_image_pruned_bf16.safetensors \
  --out-dir ./build

# 2. Put the table into the Comfy-Org checkpoint
python3 tools/build_exact_dit.py \
  --src /path/to/minimax_h3_image_pruned_bf16.safetensors \
  --exact-vectors ./build/adaln_exact_vectors.safetensors \
  --out ./build/minimax_h3_image_exact_adaln.safetensors

# 3. Quantize the 200 linear layers to NVFP4
python3 tools/quantize_nvfp4.py \
  --src ./build/minimax_h3_image_exact_adaln.safetensors \
  --out ./build/minimax_h3_image_exact_adaln_nvfp4.safetensors

# Optional: build the 51.5 GB BF16 text encoder from the official MiniMax-H3 shards
python3 tools/build_te_layer50.py \
  --official-te-dir /path/to/MiniMaxAI/MiniMax-H3/text_encoder \
  --out ./build/qwen3vl_32b_minimax_h3_bf16.safetensors
```

## License

- **Model weights (`minimax_h3_image_exact_adaln_nvfp4.safetensors`):** Derivative of [`MiniMaxAI/MiniMax-H3-Image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) and [`Comfy-Org/MiniMax-H3-Image`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image), distributed under the [MiniMax-H3-Image Community License Agreement](LICENSE-MODEL.md). Read its territory exclusions and Acceptable Use Policy before you download the weights.
- **Scripts and workflows in this repository:** [MIT License](LICENSE).
