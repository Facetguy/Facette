<p align="center"><img src="application/logo.svg" width="120" alt="Facette logo"></p>

# Facette

Turn photos of an object into a 3D model, on your own Windows PC. Your photos are not uploaded anywhere.

[Version française](README.fr.md)

## Who this public version is for

**This version is intended for users in the rest of the world: outside the European Union, the United Kingdom and South Korea.**

Facette relies on **Hunyuan3D-2** by Tencent, which is **not included** here. Its licence states that it does not apply in the European Union, the United Kingdom and South Korea, and it forbids using the tool, or showing what it produces, in those places. If you are there, this licence gives you no right to use Hunyuan3D-2, so please do not install Facette with it.

Everywhere else, you download Hunyuan3D-2 yourself and accept [its licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE), which also contains rules of use.

Facette is an independent project. Tencent is not affiliated with it, does not sponsor it and does not endorse it.

## What it does

- Builds a coloured 3D model from 1 to 10 photos of the same object (GLB, OBJ or STL).
- Takes 8 or 10 photos by itself from a 3D file, or from the link of a freely licensed Sketchfab model.
- Smooths a finished model, and prepares it for 3D printing.

The interface is in French for now.

## Works by other people

A Sketchfab link is accepted only when the work is public **and** under a licence that allows adaptations (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA). Facette refuses:

- private or deleted works;
- works marked "NoAI" by their author;
- works without a free licence, "no derivatives" licences and store licences;
- any work whose rights cannot be checked, for example when Sketchfab does not answer.

Facette then shows the credit to give to the author. For a file on your PC, Facette cannot check anything: use only your own work, or work whose author agrees.

## What you need

- Windows 11, [Python 3.12](https://www.python.org/downloads/), [Git](https://git-scm.com/).
- An NVIDIA graphics card. Facette was only tested on an RTX 5070 with 12 GB of memory, and 32 GB of RAM.
- About 60 GB of free disk space for the model weights.
- Chrome or Edge for Sketchfab links, [Blender](https://www.blender.org/download/) for photos of a 3D file.

## Install

In the folder of Facette, in a Command Prompt:

```bat
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2
py -3.12 -m venv venv
venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install -r requirements.txt
application\construire.bat
```

The last line builds `Facette.exe` with the compiler that comes with Windows. Start `Facette.exe`, or `Lancer.bat` to use your browser instead. The first start downloads the weights, so it takes a long time.

### Optional: the "Fidelite maximale" mode

This mode appears only when [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (tested with 0.46) is installed in `%USERPROFILE%\ComfyUI`, with its own environment in a `venv` folder:

```bat
git clone https://github.com/Comfy-Org/ComfyUI "%USERPROFILE%\ComfyUI"
py -3.12 -m venv "%USERPROFILE%\ComfyUI\venv"
"%USERPROFILE%\ComfyUI\venv\Scripts\python" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
"%USERPROFILE%\ComfyUI\venv\Scripts\python" -m pip install -r "%USERPROFILE%\ComfyUI\requirements.txt"
```

Then download its weights (15 GB) from the folder of Facette:

```bat
venv\Scripts\python telecharger.py fidelite
```

### Optional: finer relief

With at least two photos, Direct3D-V3 can sharpen the relief. It needs a second ComfyUI (tested with 0.50), installed the same way in `%USERPROFILE%\ComfyUI-direct3d`, and these weights (5 GB):

```bat
venv\Scripts\python telecharger.py relief
```

### Other folders

Set these environment variables to keep things elsewhere: `FACETTE_MODELES` (weights), `FACETTE_HUNYUAN`, `FACETTE_COMFYUI`, `FACETTE_DIRECT3D`.

## Credits and licences

The code of Facette is under the [GNU GPL v3](LICENSE). None of the tools and weights below are included; each one keeps its own licence, and you should read it before use.

| Tool | Used for | Licence |
|---|---|---|
| [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), Tencent | first shape, quick colours | Tencent Hunyuan 3D 2.0 Community License (not in the EU, UK and South Korea) |
| [Pixal3D](https://github.com/TencentARC/Pixal3D), TencentARC | detailed shape | MIT |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), Microsoft | decoding the shape and colours | MIT |
| [MoGe](https://github.com/microsoft/MoGe), Microsoft | depth of a photo | see its page |
| [Direct3D-V3](https://huggingface.co/Comfy-Org/Direct3D-v3) | relief | MIT |
| [DINOv3](https://github.com/facebookresearch/dinov3), Meta | reading the photos | DINOv3 License |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | running Pixal3D and Direct3D-V3 | GPL v3 |
| [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0), BRIA AI, through [rembg](https://github.com/danielgatis/rembg) | removing the background | BRIA's own licence: read it before any commercial use |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | sharper colours | BSD 3-Clause |
| [RAFT](https://github.com/princeton-vl/RAFT), through torchvision | aligning the photos | BSD 3-Clause |
| [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab) | 3D printing | GPL v3 |
| [Gradio](https://github.com/gradio-app/gradio), [trimesh](https://github.com/mikedh/trimesh) | interface, 3D files | Apache 2.0, MIT |

This page is not legal advice. Facette comes without any warranty.
