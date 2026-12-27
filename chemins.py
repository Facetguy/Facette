"""Ou se trouvent les outils et les poids des modeles. Chaque chemin peut etre change par une variable d'environnement."""
import os

ICI = os.path.dirname(os.path.abspath(__file__))
MODELES = os.environ.get("FACETTE_MODELES", os.path.join(ICI, "modeles"))        # poids telecharges : prevoir environ 60 Go
HUNYUAN = os.environ.get("FACETTE_HUNYUAN", os.path.join(ICI, "Hunyuan3D-2"))    # code de Tencent, non fourni : voir README.md
COMFYUI = os.environ.get("FACETTE_COMFYUI", os.path.join(os.path.expanduser("~"), "ComfyUI"))
DIRECT3D = os.environ.get("FACETTE_DIRECT3D", os.path.join(os.path.expanduser("~"), "ComfyUI-direct3d"))
DONNEES = os.path.join(os.environ.get("LOCALAPPDATA", ICI), "Facette")
