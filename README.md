<p align="center"><img src="application/logo.svg" width="120" alt="Photofacette logo"></p>

# Photofacette

Turn photos of an object into a 3D model, on your own Windows PC. Your photos are not uploaded anywhere.

[Version française](README.fr.md)

Up to version 1.0.1, Photofacette was called Facette.

## New in version 1.1.0: no more Hunyuan3D-2

Earlier versions needed **Hunyuan3D-2** by Tencent, whose licence excludes the European Union, the United Kingdom and South Korea. **Photofacette now works without it**, and the setup no longer downloads it.

Two other models whose licences do not allow commercial use, RMBG-2.0 and MoGe-3, were replaced by BiRefNet and MoGe-1, which are under the MIT licence. As far as we have read, none of the tools that the setup downloads is closed to a country or region of the world as a whole; please read [their licences](#credits-and-licences) yourself.

## What it does

- Builds a coloured 3D model from 1 to 10 photos of the same object (GLB, OBJ, STL or PLY).
- Takes 8 or 10 photos by itself from a 3D file, or from the link of a freely licensed Sketchfab model.
- Smooths a finished model, and prepares it for 3D printing.

A model takes about 5 to 20 minutes on an RTX 5070. One photo is enough, but Photofacette then has to guess the sides it cannot see: 4 photos (front, left, back, right) give a more faithful model.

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
- 35 to 40 GB of free disk space, most of it for the AI models.
- Chrome or Edge for Sketchfab links, [Blender](https://www.blender.org/download/) for photos of a 3D file.

## Install

1. Download `Photofacette-Setup.exe` from the [latest release](https://github.com/Facetguy/Photofacette/releases/latest).
2. Start it, choose a folder, read the licences, and click Install. No administrator rights are needed.
3. Wait: it downloads about 23 GB, or 28 GB with the finer relief. If it is interrupted, start it again and it goes on where it stopped.

The setup is not signed, so Windows may show a blue "Windows protected your PC" screen. The release page gives the SHA-256 fingerprint of the file, so that you can check that yours is the same before choosing "More info", then "Run anyway".

Everything goes into the folder you chose. To remove Photofacette, use Windows Settings > Apps: your 3D models, in the `sorties` folder, are kept.

### Language

Photofacette uses the language chosen in the setup. To change it, write `en` or `fr` in `langue.txt`, in the folder of Photofacette, then start Photofacette again.

### Install by hand

You need [Python 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/). In the folder of Photofacette, in a Command Prompt:

```bat
py -3.12 -m venv venv
venv\Scripts\python -m pip install --no-deps torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install -r requirements.txt -c application\versions-photofacette.txt
git clone --branch v0.50.0 --depth 1 https://github.com/Comfy-Org/ComfyUI
py -3.12 -m venv ComfyUI\venv
ComfyUI\venv\Scripts\python -m pip install --no-deps torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
ComfyUI\venv\Scripts\python -m pip install -r application\versions-comfyui.txt
venv\Scripts\python telecharger.py fidelite
application\construire.bat
```

The last line builds `Photofacette.exe` with the compiler that comes with Windows. Start `Photofacette.exe`, or `Lancer.bat` to use your browser instead.

For a finer relief from two photos up, also run `venv\Scripts\python telecharger.py relief`.

### Quick modes (optional)

The "Fast" and "Quality" modes of the earlier versions still exist, but they need Hunyuan3D-2, which you have to add yourself. **Do not do this in the European Union, the United Kingdom or South Korea**: [its licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE) does not apply there, and it forbids using the tool, or showing what it produces, in those places. Elsewhere, read this licence first, then:

```bat
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2
venv\Scripts\python telecharger.py base
```

If you update an earlier version with the setup, your Hunyuan3D-2 folder is kept and the quick modes stay. To remove them, delete this folder.

### Other folders

Set these environment variables to keep things elsewhere: `PHOTOFACETTE_MODELES` (AI models), `PHOTOFACETTE_HUNYUAN`, `PHOTOFACETTE_COMFYUI`, `PHOTOFACETTE_DIRECT3D`.

### Build the setup

`python application\installateur.py` makes `Photofacette-Setup.exe` from `application\Installateur.cs` and the files of this repository.

## Credits and licences

The code of Photofacette is under the [GNU GPL v3](LICENSE). None of the tools and weights below are included; each one keeps its own licence, and you should read it before use.

| Tool | Used for | Licence |
|---|---|---|
| [Pixal3D](https://github.com/TencentARC/Pixal3D), TencentARC | 3D shape | MIT |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), Microsoft | decoding the shape and colours | MIT |
| [MoGe-1](https://huggingface.co/Ruicheng/moge-vitl), Microsoft | depth of a photo | MIT |
| [Direct3D-V3](https://huggingface.co/Comfy-Org/Direct3D-v3) | relief | MIT |
| [DINOv3](https://github.com/facebookresearch/dinov3), Meta | reading the photos | [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | running Pixal3D and Direct3D-V3 | GPL v3 |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | removing the background | MIT |
| [U²-Net](https://github.com/xuebinqin/U-2-Net), through [rembg](https://github.com/danielgatis/rembg) | removing the background when BiRefNet fails | Apache 2.0, MIT |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | sharper colours | BSD 3-Clause |
| [RAFT](https://github.com/princeton-vl/RAFT), through torchvision | aligning the photos | BSD 3-Clause |
| [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab) | 3D printing | GPL v3 |
| [Gradio](https://github.com/gradio-app/gradio), [trimesh](https://github.com/mikedh/trimesh) | interface, 3D files | Apache 2.0, MIT |
| [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), Tencent: **optional, not downloaded by the setup** | quick modes | Tencent Hunyuan 3D 2.0 Community License (not in the EU, UK and South Korea) |

Photofacette is an independent project. The authors of these tools are not affiliated with it, do not sponsor it and do not endorse it.

This page is not legal advice. Photofacette comes without any warranty.
