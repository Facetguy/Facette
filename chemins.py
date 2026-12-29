"""Ou se trouvent les outils et les poids des modeles. Chaque chemin peut etre change par une variable d'environnement."""
import os

ICI = os.path.dirname(os.path.abspath(__file__))


def _comfyui(nom):
    """Celui pose par l'installateur a cote de ce script ; sinon celui du dossier de l'utilisateur."""
    ici = os.path.join(ICI, "ComfyUI")
    return ici if os.path.exists(os.path.join(ici, "main.py")) else os.path.join(os.path.expanduser("~"), nom)


MODELES = os.environ.get("PHOTOFACETTE_MODELES", os.path.join(ICI, "modeles"))        # poids telecharges : prevoir environ 60 Go
HUNYUAN = os.environ.get("PHOTOFACETTE_HUNYUAN", os.path.join(ICI, "Hunyuan3D-2"))    # code de Tencent, facultatif et non fourni : voir README.md
COMFYUI = os.environ.get("PHOTOFACETTE_COMFYUI", _comfyui("ComfyUI"))
DIRECT3D = os.environ.get("PHOTOFACETTE_DIRECT3D", _comfyui("ComfyUI-direct3d"))
POIDS_DIRECT3D = os.path.join(MODELES, "direct3d")
DONNEES = os.path.join(ICI, "donnees")  # journal, profil de la fenetre
