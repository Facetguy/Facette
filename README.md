<p align="center"><img src="application/logo.svg" width="120" alt="Photofacette logo"></p>

# Photofacette

Turn photos of an object into a 3D model, on your own Windows PC. Your photos are not uploaded anywhere.

[Version française](README.fr.md)

Up to version 1.0.1, Photofacette was called Facette.

## Who this public version is for

**This version is intended for users in the rest of the world: outside the European Union, the United Kingdom and South Korea.**

Photofacette relies on **Hunyuan3D-2** by Tencent, which is **not included** here. Its licence states that it does not apply in the European Union, the United Kingdom and South Korea, and it forbids using the tool, or showing what it produces, in those places. If you are there, this licence gives you no right to use Hunyuan3D-2, so please do not install Photofacette with it.

Everywhere else, Hunyuan3D-2 is downloaded to your PC straight from Tencent's page once you have accepted [its licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE), which also contains rules of use.

Photofacette is an independent project. Tencent is not affiliated with it, does not sponsor it and does not endorse it.

## What it does

- Builds a coloured 3D model from 1 to 10 photos of the same object (GLB, OBJ or STL).
- Takes 8 or 10 photos by itself from a 3D file, or from the link of a freely licensed Sketchfab model.
- Smooths a finished model, and prepares it for 3D printing.

The interface is in English and in French.

## Works by other people

A Sketchfab link is accepted only when the work is public **and** under a licence that allows adaptations (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA). Photofacette refuses:

- private or deleted works;
- works marked "NoAI" by their author;
- works without a free licence, "no derivatives" licences and store licences;
- any work whose rights cannot be checked, for example when Sketchfab does not answer.

Photofacette then shows the credit to give to the author. For a file on your PC, Photofacette cannot check anything: use only your own work, or work whose author agrees.

## What you need

- Windows 11.
- An NVIDIA graphics card with a recent driver (580 or newer). Photofacette was only tested on an RTX 5070 with 12 GB of memory, and 32 GB of RAM.
- 45 to 70 GB of free disk space, most of it for the AI models.
- Chrome or Edge for Sketchfab links, [Blender](https://www.blender.org/download/) for photos of a 3D file.

## Install

1. Download `Photofacette-Setup.exe` from the [latest release](https://github.com/Facetguy/Photofacette/releases/latest).
2. Start it, choose a folder, read the licences, and click Install. No administrator rights are needed.
3. Wait: it downloads 15 to 40 GB, depending on what you tick. If it is interrupted, start it again and it goes on where it stopped.

The setup is not signed, so Windows may show a blue "Windows protected your PC" screen. The release page gives the SHA-256 fingerprint of the file, so that you can check that yours is the same before choosing "More info", then "Run anyway".

Everything goes into the folder you chose. To remove Photofacette, use Windows Settings > Apps: your 3D models, in the `sorties` folder, are kept.

### Language

Photofacette uses the language chosen in the setup. To change it, write `en` or `fr` in `langue.txt`, in the folder of Photofacette, then start Photofacette again.

### Install by hand

You need [Python 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/). In the folder of Photofacette, in a Command Prompt:

```bat
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2
py -3.12 -m venv venv
venv\Scripts\python -m pip install --no-deps torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install -r requirements.txt -c application\versions-photofacette.txt
venv\Scripts\python telecharger.py base
application\construire.bat
```

The last line builds `Photofacette.exe` with the compiler that comes with Windows. Start `Photofacette.exe`, or `Lancer.bat` to use your browser instead.

The "Maximum fidelity" mode appears only when [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and its models are there:

```bat
git clone --branch v0.50.0 --depth 1 https://github.com/Comfy-Org/ComfyUI
py -3.12 -m venv ComfyUI\venv
ComfyUI\venv\Scripts\python -m pip install --no-deps torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
ComfyUI\venv\Scripts\python -m pip install -r application\versions-comfyui.txt
venv\Scripts\python telecharger.py fidelite
```

For a finer relief from two photos up, also run `venv\Scripts\python telecharger.py relief`.

### Other folders

Set these environment variables to keep things elsewhere: `PHOTOFACETTE_MODELES` (AI models), `PHOTOFACETTE_HUNYUAN`, `PHOTOFACETTE_COMFYUI`, `PHOTOFACETTE_DIRECT3D`.

### Build the setup

`python application\installateur.py` makes `Photofacette-Setup.exe` from `application\Installateur.cs` and the files of this repository.

## Credits and licences

The code of Photofacette is under the [GNU GPL v3](LICENSE). None of the tools and weights below are included; each one keeps its own licence, and you should read it before use.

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

This page is not legal advice. Photofacette comes without any warranty.
