"""Trie les petits morceaux detaches d'une sculpture. Presque tous sont des miettes a jeter, mais parfois une vraie piece fine (la pointe
d'un bouclier) n'est pas soudee au reste. On garde un petit morceau si toutes les photos le confirment : il reste partout dans le contour
de l'objet, et sans lui il manquerait quelque chose sur deux photos au moins."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def grossi(m, r):
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > .5


@torch.inference_mode()
def trie(v, f, vues, petit=.01, dedans=.95, pixels=60, journal=print):
    """v, f : maillage soude dans le cube unite, repere GLB. petit : part du plus gros morceau, en nombre de triangles. vues : comme dans
    fentes.py. Renvoie les triangles a garder (vrai ou faux). Avec moins de deux photos, tous les petits morceaux sont jetes."""
    t = f.cpu().numpy()
    n, qui = connected_components(coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(len(v), len(v))), False)
    taille = np.bincount(qui[t[:, 0]], minlength=n)
    garde = taille >= petit * taille.max()
    doute = np.flatnonzero(~garde & (taille > 0))
    if len(doute) and len(vues) > 1:
        dev = v.device
        X = v[:, [0, 2, 1]] * torch.tensor([1., -1., 1.], device=dev)  # repere GLB -> repere de travail
        gros = torch.as_tensor(garde[qui], device=dev)
        rang = np.full(n, -1)
        rang[doute] = np.arange(len(doute))
        lequel = torch.as_tensor(rang[qui], device=dev)
        p = (lequel >= 0).nonzero()[:, 0]
        lequel, bon, manque = lequel[p], torch.ones(len(doute), dtype=torch.bool, device=dev), torch.zeros(len(doute), device=dev)
        nombre = torch.bincount(lequel, minlength=len(doute)).clamp(min=1)
        for x in vues.values():
            c2w, masque = torch.as_tensor(x["c2w"], dtype=torch.float32, device=dev), torch.as_tensor(x["masque"], device=dev) > .5
            cote = masque.shape[0]
            q = (X - c2w[:3, 3]) @ c2w[:3, :3]
            k = cote / 2 / math.tan(math.radians(float(x["fov"])) / 2)
            ou = torch.stack([-k * q[:, 1] / -q[:, 2], k * q[:, 0] / -q[:, 2]], 1) + cote / 2
            ok, ou = ((ou >= 0) & (ou < cote)).all(1), ou.long().clamp(0, cote - 1)
            couvert = torch.zeros(cote, cote, dtype=torch.bool, device=dev)
            couvert[tuple(ou[gros & ok].T)] = True
            couvert, large = grossi(couvert, 2), grossi(masque, 3)
            y, z = ou[p].T
            bon &= torch.bincount(lequel, (ok[p] & large[y, z]).double(), minlength=len(doute)) >= dedans * nombre
            i = ok[p] & masque[y, z] & ~couvert[y, z]
            seuls = torch.unique(lequel[i] * cote * cote + y[i] * cote + z[i]) // (cote * cote)
            manque += torch.bincount(seuls, minlength=len(doute)) >= pixels
        bon &= manque >= 2
        garde[doute[bon.cpu().numpy()]] = True
        journal(f"[miettes] {len(doute)} petits morceaux, {int(bon.sum())} confirmes par les photos : {taille[doute[bon.cpu().numpy()]].tolist()} triangles")
    return torch.as_tensor(garde[qui[t[:, 0]]], device=f.device)
