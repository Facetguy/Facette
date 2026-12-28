"""Les poids de Hunyuan3D-2 et du detourage : ou ils sont ranges, et comment ils sont telecharges. A importer avant huggingface_hub et rembg."""
import os
import time

import chemins
from langue import tr

os.makedirs(chemins.MODELES, exist_ok=True)
os.environ.setdefault("HF_HOME", chemins.MODELES)
os.environ.setdefault("U2NET_HOME", os.path.join(chemins.MODELES, "rembg"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

UNE_VUE = ("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0")
PLUSIEURS_VUES = ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv")
DETOURAGE = "bria-rmbg"


def telecharge(depot, motifs, sauf=None):
    """Renvoie le dossier du depot, telecharge s'il manque. Reprend ou il en etait apres une coupure du reseau."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.file_download import are_symlinks_supported
    # Bug huggingface_hub : ce test, fait pendant le telechargement en parallele, laisse d'autres fils
    # tenter des liens symboliques que Windows refuse (WinError 1314). Le faire d'abord, seul.
    are_symlinks_supported()
    for essai in range(1, 4):
        try:
            return snapshot_download(depot, allow_patterns=motifs, ignore_patterns=sauf)
        except Exception as e:
            print(tr(f"[!] Telechargement de {depot} interrompu (essai {essai}/3) : {e}", f"[!] Download of {depot} interrupted (attempt {essai}/3): {e}"))
            if essai == 3:
                raise RuntimeError(tr(f"telechargement de {depot} impossible (verifie la connexion internet)",
                                      f"{depot} could not be downloaded (check your internet connection)")) from e
            time.sleep(5)


def forme(cle):
    """Le dossier d'un modele de forme. Sans filtre, le code de Tencent telechargerait aussi plusieurs copies inutiles des memes poids."""
    return telecharge(cle[0], [f"{cle[1]}/config.yaml", f"{cle[1]}/model.fp16.safetensors"])


def detourage():
    from rembg.sessions import sessions
    return sessions[DETOURAGE].download_models()
