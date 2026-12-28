"""Comble les fentes que la sculpture invente. La ou un objet en cache un autre (epaules sous un casque), Pixal3D laisse des lames
separees et des pointes au lieu de plaques pleines, et perce de faux trous. Une fente etroite et profonde n'est comblee que si une photo
qui la voit y montre une surface continue : meme orientation et meme couleur qu'autour. On est plus exigeant pour les fentes larges, qui
separent souvent deux vraies pieces (plaques qui se chevauchent, ceinture). Un vrai jour (entre l'epee et le corps, entre
deux doigts) reste ouvert."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .plein import matiere, surface


def boule(r, dev):
    k = torch.arange(-math.floor(r), math.floor(r) + 1, device=dev)
    return ((k[:, None, None] ** 2 + k[:, None] ** 2 + k ** 2) <= r * r)[None, None].half()


def grossit(m, b):
    """Epaissit une matiere (n x n x n, vrai ou faux) d'une boule."""
    return F.conv3d(m.half()[None, None], b, padding=b.shape[-1] // 2)[0, 0] > .5


def flou(x, s, dims):
    """Moyenne ponderee (gaussienne) selon les dernieres dimensions."""
    r = max(1, math.ceil(3 * s))
    k = torch.exp(-.5 * (torch.arange(-r, r + 1, device=x.device) / s) ** 2)
    k = (k / k.sum()).to(x.dtype)
    for i in range(dims):
        forme, bord = [1, 1] + [1] * dims, [0] * dims
        forme[2 + i], bord[i] = -1, r
        x = (F.conv2d if dims == 2 else F.conv3d)(x, k.reshape(forme), padding=bord)
    return x


def continu(relief, couleur, masque, cote, y, x, droit, ecart):
    """La photo montre-t-elle aux pixels (y, x) une seule et meme surface ? Autour : une seule orientation, une seule couleur (en
    logarithme). Une sangle posee sur une armure, ou le bord d'un objet, separe deux matieres : on ne les soude pas."""
    s = 6 * cote / 1024
    m = flou(torch.cat([relief * masque, couleur * masque, couleur ** 2 * masque, masque[None]])[:, None], s, 2)[:, 0]
    w = m[9].clamp(min=1e-3)
    varie = (m[6:9] / w - (m[3:6] / w) ** 2).clamp(min=0).sqrt().amax(0)
    return (((m[:3] / w).norm(dim=0) > droit) & (varie < ecart) & (m[9] > .6))[y, x]


@torch.inference_mode()
def comble(emballage, vues, n=512, rayon=.018, profond=.006, part=.5, poids=.05, strict=(.95, .12), souple=(.93, .3), fine=.08, journal=print):
    """emballage : maillage ferme (sommets, faces) dans le cube unite, repere GLB. vues : {nom: c2w, fov, relief, couleur, masque}, cameras
    dans le repere de travail (Z en haut). Renvoie de quoi boucher les fentes (sommets, faces), qui deborde un peu dans la matiere."""
    dev = emballage[0].device
    plein = torch.as_tensor(matiere(*emballage, n), device=dev)
    b = boule(rayon * n, dev)
    ferme = ~grossit(~grossit(plein, b), b)
    fente = ferme & ~plein
    ijk = fente.nonzero()
    if not len(ijk):
        return None
    X = ((ijk + .5) / n - .5)[:, [0, 2, 1]] * torch.tensor([1., -1., 1.], device=dev)  # repere GLB -> repere de travail
    occupe, dans = plein.reshape(-1), fente.reshape(-1)

    def case(P):
        """Numero de la case de chaque point, et s'il est dans le cube."""
        q = ((torch.stack([P[:, 0], P[:, 2], -P[:, 1]], 1) + .5) * n).floor().long()
        ok = ((q >= 0) & (q < n)).all(1)
        q = q.clamp(0, n - 1)
        return (q[:, 0] * n + q[:, 1]) * n + q[:, 2], ok

    mince = flou(fente.half()[None, None], .012 * n, 3)[0, 0][tuple(ijk.T)] < fine  # fente fine : peu de vide autour
    d2 = n // 2
    pour, total = (torch.zeros(d2 ** 3, device=dev) for _ in range(2))
    ou = ((ijk[:, 0] // 2) * d2 + ijk[:, 1] // 2) * d2 + ijk[:, 2] // 2
    minimum = max(2, round(profond * n))
    for nom, v in vues.items():
        c2w = torch.as_tensor(v["c2w"], dtype=torch.float32, device=dev)
        vers = c2w[:3, 3] - X
        vers = vers / vers.norm(dim=1, keepdim=True)
        # profondeur de la fente dans l'axe de la photo : vides devant et derriere ce cube
        creux = torch.ones(len(X), device=dev)
        for sens, zone in ((1, dans), (-1, ~occupe)):
            suite = torch.ones(len(X), dtype=torch.bool, device=dev)
            for k in range(1, minimum + 1):
                c, ok = case(X + sens * vers * (k / n))
                suite &= ok & zone[c]
                creux += suite
        i = (creux >= minimum).nonzero()[:, 0]
        for k in range(1, 2 * n):  # la photo le voit-elle ? on remonte vers l'appareil jusqu'a sortir du cube
            c, ok = case(X[i] + vers[i] * (k / n))
            if k == 1:
                libre, vivant = [], i
            bute = ok & occupe[c]
            libre.append(i[~ok])
            i = i[ok & ~bute]
            if not len(i):
                break
        i = torch.cat([*libre, i])
        q = (X[i] - c2w[:3, 3]) @ c2w[:3, :3]
        relief = torch.as_tensor(v["relief"], device=dev).float().permute(2, 0, 1) / 127.5 - 1
        couleur, masque = (torch.as_tensor(v[k], device=dev).float() for k in ("couleur", "masque"))
        couleur = couleur.permute(2, 0, 1)
        cote = masque.shape[0]
        f = cote / 2 / math.tan(math.radians(float(v["fov"])) / 2)
        x, y = (f * q[:, 0] / -q[:, 2] + cote / 2).round().long(), (-f * q[:, 1] / -q[:, 2] + cote / 2).round().long()
        ok = (x >= 0) & (x < cote) & (y >= 0) & (y < cote)
        i, x, y = i[ok], x[ok], y[ok]
        ok = masque[y, x] > .5
        i, x, y = i[ok], x[ok], y[ok]
        if not len(i):
            continue
        relief = relief / relief.norm(dim=0).clamp(min=1e-6)
        oui = continu(relief, couleur, masque, cote, y, x, *strict) | mince[i] & continu(relief, couleur, masque, cote, y, x, *souple)
        total.index_add_(0, ou[i], torch.ones(len(i), device=dev))
        pour.index_add_(0, ou[i], oui.float())
        journal(f"[fentes] {nom} : voit {len(i)} cubes, surface continue pour {float(oui.float().mean()):.0%}")
    avis = flou(torch.stack([pour, total]).reshape(2, 1, d2, d2, d2), .008 * d2, 3)[:, 0].reshape(2, -1)
    choix = (avis[1, ou] > poids) & (avis[0, ou] > part * avis[1, ou])
    journal(f"[fentes] {int(choix.sum())} cubes combles sur {len(ijk)}, {float(choix.sum()) / float(plein.sum()):.2%} de la matiere")
    if int(choix.sum()) < 50:
        return None
    m = torch.zeros(n, n, n, dtype=torch.bool, device=dev)
    m[tuple(ijk[choix].T)] = True
    m |= plein & grossit(m, boule(2.5, dev))  # prend appui dans la matiere voisine
    champ = flou(m.float()[None, None], .8, 3)[0, 0] - .5
    champ[[0, -1]] = champ[:, [0, -1]] = champ[:, :, [0, -1]] = -.5
    s, t = surface(champ)
    return (s + .5) / n - .5, t


def lis_vues(chemin):
    with np.load(chemin) as z:
        return {v: {k: z[f"{v}_{k}"] for k in ("c2w", "fov", "relief", "couleur", "masque")} for v in z["vues"].tolist()}
