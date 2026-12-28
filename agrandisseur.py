"""
Agrandissement x4 des vues de texture avec Real-ESRGAN (x4plus), en PyTorch pur : aucun paquet a installer.
Hunyuan3D-Paint peint des vues de 512 px, que le code d'origine etire ensuite a 2048 px (d'ou le flou).
Ici elles sont agrandies par IA, comme Tencent le fait dans Hunyuan3D-2.1.
Reseau et poids : https://github.com/xinntao/Real-ESRGAN (licence BSD-3-Clause).
"""
import hashlib
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from langue import tr

URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"


class _Dense(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(4):
            feats.append(F.leaky_relu(getattr(self, f"conv{i + 1}")(torch.cat(feats, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(feats, 1))


class _RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _Dense(), _Dense(), _Dense()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    """Reseau x4plus ; les noms des couches sont ceux du fichier de poids officiel."""

    def __init__(self, nf=64, blocs=23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB() for _ in range(blocs)])
        for nom in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
            setattr(self, nom, nn.Conv2d(nf, nf, 3, 1, 1))
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x):
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        for conv in (self.conv_up1, self.conv_up2):
            f = F.leaky_relu(conv(F.interpolate(f, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(f), 0.2))


def _empreinte(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while bloc := f.read(1 << 20):
            h.update(bloc)
    return h.hexdigest()


def _poids(dossier):
    """Chemin du fichier de poids (64 Mo), telecharge et verifie au premier usage."""
    chemin = os.path.join(dossier, "RealESRGAN_x4plus.pth")
    if not os.path.exists(chemin):
        os.makedirs(dossier, exist_ok=True)
        print(tr("[*] Telechargement de Real-ESRGAN (64 Mo, une seule fois)...", "[*] Downloading Real-ESRGAN (64 MB, only once)..."))
        with urllib.request.urlopen(URL, timeout=60) as r, open(chemin + ".part", "wb") as f:
            while bloc := r.read(1 << 20):
                f.write(bloc)
        if _empreinte(chemin + ".part") != SHA256:
            raise RuntimeError(tr("fichier Real-ESRGAN abime ou incomplet", "Real-ESRGAN file damaged or incomplete"))
        os.replace(chemin + ".part", chemin)
    return chemin


class Agrandisseur:
    def __init__(self, dossier, device="cuda"):
        self.device, self.dtype = device, (torch.float16 if device == "cuda" else torch.float32)
        etat = torch.load(_poids(dossier), map_location="cpu", weights_only=True)["params_ema"]
        self.reseau = RRDBNet()
        self.reseau.load_state_dict(etat)  # strict : echoue si un seul poids manque
        self.reseau = self.reseau.eval().to(device, self.dtype)

    @torch.inference_mode()
    def __call__(self, image):
        x = torch.from_numpy(np.array(image.convert("RGB"))).to(self.device, self.dtype) / 255
        y = self.reseau(x.permute(2, 0, 1)[None])[0].float().clamp(0, 1)
        return Image.fromarray((y.permute(1, 2, 0) * 255).round().byte().cpu().numpy())


class VuesAgrandies:
    """Remplace le modele multi-vues de Hunyuan3D-Paint : memes appels, mais vues agrandies x4.
    `anti_reflets` (deja utilise a ce stade) quitte d'abord le GPU : sinon 12 Go de VRAM ne suffisent pas et la
    peinture est ~7 fois plus lente. Si l'agrandissement echoue, les vues d'origine sont rendues telles quelles."""

    def __init__(self, modele, anti_reflets, dossier, device="cuda"):
        self.modele, self.anti_reflets, self.dossier, self.device = modele, anti_reflets, dossier, device
        self._agrandisseur = None

    @property
    def pipeline(self):
        return self.modele.pipeline

    def __call__(self, *args, **kwargs):
        self.anti_reflets.release()
        torch.cuda.empty_cache()
        vues = self.modele(*args, **kwargs)
        try:
            torch.cuda.empty_cache()
            if self._agrandisseur is None:
                self._agrandisseur = Agrandisseur(self.dossier, self.device)
            return [self._agrandisseur(v) for v in vues]
        except Exception as e:
            print(tr("[!] Agrandissement des textures ignore : ", "[!] Texture upscaling skipped: ") + f"{type(e).__name__}: {e}")
            return vues
