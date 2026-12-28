"""Downloads the weights in advance / Telecharge les poids a l'avance :
    venv\\Scripts\\python telecharger.py base         (11 GB / Go : otherwise done at the first start / sinon fait au premier demarrage)
    venv\\Scripts\\python telecharger.py fidelite     (15 GB / Go : "Maximum fidelity", "Fidelite maximale")
    venv\\Scripts\\python telecharger.py relief       (5 GB / Go : finer relief / relief plus fin)
If a download stops, run the same command again: it goes on. / Un telechargement coupe reprend ou il en etait : relance la meme commande."""
import os
import sys

import modeles  # regle ou ranger les poids : a importer en premier
import affinage
import pixal3d
from langue import tr

LOTS = {"fidelite": (pixal3d.FICHIERS, pixal3d.POIDS), "relief": (affinage.FICHIERS, affinage.POIDS)}


def depot(lot, fichier):
    if lot == "relief":
        return "Comfy-Org/Direct3D-v3"
    return "Comfy-Org/MoGe" if fichier == pixal3d.MOGE else "Comfy-Org/Pixal3D"


def base():
    noms = [cle[1] for cle in (modeles.UNE_VUE, modeles.PLUSIEURS_VUES)] + [modeles.DETOURAGE]
    for n, nom in enumerate(noms, 1):
        print(f"[{n}/{len(noms)}] {nom}", flush=True)
        modeles.detourage() if nom == modeles.DETOURAGE else modeles.forme((modeles.UNE_VUE, modeles.PLUSIEURS_VUES)[n - 1])
    print(tr("Tout est la :", "All done:"), modeles.chemins.MODELES)


if __name__ == "__main__":
    lot = sys.argv[1] if len(sys.argv) == 2 else ""
    if lot == "base":
        sys.exit(base())
    if lot not in LOTS:
        sys.exit(__doc__)
    from huggingface_hub import hf_hub_download
    fichiers, dossier = LOTS[lot]
    for n, (sous_dossier, fichier) in enumerate(fichiers, 1):
        print(f"[{n}/{len(fichiers)}] {fichier}", flush=True)
        hf_hub_download(depot(lot, fichier), f"{sous_dossier}/{fichier}", local_dir=dossier)
    print(tr("Tout est la :", "All done:"), dossier)
