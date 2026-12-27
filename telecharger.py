"""Telecharge les poids facultatifs, depuis Hugging Face :
    venv\\Scripts\\python telecharger.py fidelite     (15 Go : mode "Fidelite maximale")
    venv\\Scripts\\python telecharger.py relief       (5 Go : relief plus fin, avec au moins deux photos)
Un telechargement coupe reprend ou il en etait : relance la meme commande."""
import os
import sys

from huggingface_hub import hf_hub_download

import affinage
import pixal3d

LOTS = {"fidelite": (pixal3d.FICHIERS, pixal3d.POIDS), "relief": (affinage.FICHIERS, os.path.join(affinage.COMFYUI, "models"))}


def depot(lot, fichier):
    if lot == "relief":
        return "Comfy-Org/Direct3D-v3"
    return "Comfy-Org/MoGe" if fichier == pixal3d.MOGE else "Comfy-Org/Pixal3D"


if __name__ == "__main__":
    lot = sys.argv[1] if len(sys.argv) == 2 else ""
    if lot not in LOTS:
        sys.exit(__doc__)
    fichiers, dossier = LOTS[lot]
    if lot == "relief" and not os.path.isdir(affinage.COMFYUI):
        sys.exit(f"Installe d'abord ComfyUI dans {affinage.COMFYUI} (voir README.md)")
    for n, (sous_dossier, fichier) in enumerate(fichiers, 1):
        print(f"[{n}/{len(fichiers)}] {fichier}")
        hf_hub_download(depot(lot, fichier), f"{sous_dossier}/{fichier}", local_dir=dossier)
    print("Tout est la :", dossier)
