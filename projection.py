"""
Reporte les vraies couleurs des images de depart sur un modele 3D (mode "Fidelite maximale" de app.py).

Le modele de Pixal3D est deja cale sur les images : on connait la camera de chacune. Il reste a :
  1. reconnaitre les memes details sur le modele et sur l'image (RAFT), pour affiner les cameras ;
  2. deplacer legerement la surface pour qu'elle coincide avec les images ;
  3. y graver les details des images et equilibrer la gauche et la droite (relief.py) ;
  4. copier les couleurs des images, en accordant les vues entre elles ;
  5. garder ailleurs la couleur generee ("fond"), accordee a celle des zones vues.

Lance dans un processus a part (python projection.py tache.json) : sa memoire est rendue a la fin et une
panne ne touche pas l'appli. Repere de travail : Z en haut, l'avant de l'objet regarde vers -Y.
"""
import hashlib
import io
import json
import math
import os
import struct
import sys
import time
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn.functional as nnf
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import cameras
import rasteriseur
import relief
from langue import tr

RES = 1024  # taille des vues de travail
MARGE, DOUTE = 14, 48  # derriere le bord d'un objet qui passe devant : pixels ignores, puis pixels a verifier
AUTOUR = [(0, 0)] + [(r, 2 * math.pi * (k + r / 8) / 8) for r in (3, 6) for k in range(8)]  # pixels voisins : distance, direction
ECART = 1.6  # plus forte correction des couleurs generees, en logarithme (a .8, un train orange restait rouge du cote cache)
BRUIT = .03  # ajoute aux couleurs avant d'en prendre le logarithme : le noir ne devient pas infini
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RAFT_URL = "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
RAFT_SHA = "ff5fadd5"  # debut de l'empreinte SHA-256, convention des poids de PyTorch
T0 = time.time()


def dit(*a):
    print(*a, f"[{time.time() - T0:.0f} s]", flush=True)


def flou(a, s):
    a = np.asarray(a, np.float32)
    if s < 6 or DEV == "cpu":
        return cv2.GaussianBlur(a, (0, 0), s)
    n = int(round(s * 8 + 1)) | 1  # grand flou : le meme calcul sur la carte graphique, dix fois plus rapide
    k = torch.as_tensor(cv2.getGaussianKernel(n, s, cv2.CV_32F)[:, 0], device=DEV)
    x = torch.as_tensor(a, device=DEV)
    x = (x[None] if a.ndim == 2 else x.permute(2, 0, 1))[:, None]
    x = nnf.conv2d(nnf.pad(x, (n // 2, n // 2, 0, 0), "reflect"), k.view(1, 1, 1, -1))
    x = nnf.conv2d(nnf.pad(x, (0, 0, n // 2, n // 2), "reflect"), k.view(1, 1, -1, 1))[:, 0]
    return (x[0] if a.ndim == 2 else x.permute(1, 2, 0)).cpu().numpy()


def rampe(t, a, b):
    """0 sous a, 1 au-dessus de b, lineaire entre les deux (numpy ou torch)."""
    return ((t - a) / (b - a)).clip(0, 1)


def unite(n):
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def tt(a, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), device=DEV).to(dtype)


def lit(im, x, y):
    """Lecture bilineaire de l'image im (H x L x C) aux points (x, y) en pixels, sur le GPU."""
    h, l = im.shape[:2]
    g = torch.stack([2 * x / l - 1, 2 * y / h - 1], -1)[None, None]
    im = im.reshape(h, l, -1).permute(2, 0, 1)[None]
    return nnf.grid_sample(im, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T


def lit_proche(im, x, y):
    h, l = im.shape[:2]
    return im[y.long().clamp(0, h - 1), x.long().clamp(0, l - 1)]


class Vue:
    """Une image de depart et sa camera (c2w : camera vers objet ; fov : champ horizontal en degres)."""
    connu = False  # position exacte de l'appareil connue (photos prises par liens.py)

    def __init__(self, nom, d):
        self.nom, self.c2w, self.fov = nom, np.array(d["c2w"], float), float(d["fov"])
        a = np.asarray(Image.open(d["image"]).convert("RGBA"), np.float32) / 255
        self.hd = a[..., :3]
        p = cv2.resize(a, (RES, RES), interpolation=cv2.INTER_AREA)
        self.image, self.masque = p[..., :3] * p[..., 3:], p[..., 3] > .5
        # orientation de la surface en chaque pixel, estimee par MoGe (repere de l'appareil)
        self.relief = np.asarray(Image.open(d["relief"]).convert("RGB"), np.float32) / 127.5 - 1 if d.get("relief") else None

    @property
    def focale(self):
        return RES / 2 / math.tan(math.radians(self.fov) / 2)

    def projette(self, X):
        """Position dans l'image (pixels de RES) et profondeur des points X (numpy ou torch)."""
        c = self.c2w if isinstance(X, np.ndarray) else tt(self.c2w, X.dtype)
        q = (X - c[:3, 3]) @ c[:3, :3]
        d, f = -q[:, 2], self.focale
        return f * q[:, 0] / d + RES / 2, -f * q[:, 1] / d + RES / 2, d

    def json(self):
        return {"c2w": self.c2w.tolist(), "fov": self.fov}


class Modele:
    """Maillage d'un GLB (un seul objet, une seule texture). Les sommets dedoubles par le depliage de la texture
    sont soudes dans `pos` ; `soude` donne pour chaque sommet du fichier son numero soude."""

    def __init__(self, chemin):
        scene = trimesh.load(chemin, process=False)
        geo = next(iter(scene.geometry.values())) if hasattr(scene, "geometry") else scene
        v = np.asarray(geo.vertices, float)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
        _, premier, soude = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
        self.soude, self.pos = soude.reshape(-1), v[premier]
        self.uv = np.asarray(geo.visual.uv, float)
        self.matiere = geo.visual.material
        self.triangles(np.asarray(geo.faces).astype(np.int64))

    def triangles(self, faces):
        self.faces = faces
        self.fs = self.soude[faces]  # triangles en numeros soudes
        self.ft = tt(faces, torch.int64)
        self.normales()

    def voisins(self):
        a = np.sort(np.concatenate([self.fs[:, [0, 1]], self.fs[:, [1, 2]], self.fs[:, [2, 0]]]), 1)
        a = np.unique(a[a[:, 0] != a[:, 1]], axis=0)
        self.a0, self.a1 = tt(a[:, 0], torch.int64), tt(a[:, 1], torch.int64)
        self.degre = torch.bincount(torch.cat([self.a0, self.a1]), minlength=len(self.pos)).clamp(min=1)

    def morceaux_perdus(self, vues, part=.03, ecart=.01, loin=.04):
        """Retire les petits morceaux detaches de l'objet et invisibles sur les images : rien ne prouve qu'ils existent. Retire aussi
        ceux qu'on voit mais qui flottent loin de l'objet sans rien changer a sa silhouette : deux images mal accordees ont donne deux
        fois la meme piece (la poignee d'une epee, une fois devant et une fois derriere)."""
        n, lien = connected_components(coo_matrix((np.ones(len(self.fs) * 2), (self.fs[:, [0, 1]].ravel(), self.fs[:, [1, 2]].ravel())),
                                                  shape=(len(self.pos),) * 2), directed=False)
        qui, p, f = lien[self.fs[:, 0]], self.pos, self.fs
        aire = np.bincount(qui, np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1), n)
        vus, tout = set(), self.faces
        silhouettes = lambda: np.array([recouvrement(self.rendu(vue, None) > 0, vue.masque) for vue in vues])
        for vue in vues:
            tri = self.rendu(vue, None)
            vus |= set(qui[tri[tri > 0] - 1].tolist())
        retire, avant = [], silhouettes()
        for k in np.where((aire > 0) & (aire < part * aire.sum()))[0]:
            sien, reste = np.unique(f[qui == k]), np.unique(f[qui != k])
            d = cKDTree(p[reste]).query(p[sien])[0].min()
            if k in vus and d > loin:
                self.triangles(tout[qui != k])
                double = (silhouettes() > avant - .002).all()
                self.triangles(tout)
            if d > ecart and (k not in vus or d > loin and double):
                retire.append(k)
        if retire:
            self.triangles(self.faces[~np.isin(qui, retire)])
        return len(retire)

    def normales(self):
        p, f = self.pos, self.fs
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        self.nor = unite(np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1))

    def couleurs(self, texture):
        """Couleur de la texture a chaque sommet, en logarithme."""
        premier, t = np.zeros(len(self.pos), int), texture.shape[0]
        premier[self.soude] = np.arange(len(self.soude))
        uv = tt(self.uv[premier])
        return (lit(texture, uv[:, 0] * t, (1 - uv[:, 1]) * t) + BRUIT).log()

    def etale(self, x, tours):
        """Moyenne avec les sommets voisins, `tours` fois (lisse une grandeur sur la surface)."""
        x = tt(np.asarray(x, np.float32))
        x = x if x.ndim == 2 else x[:, None]
        for _ in range(tours):
            s = torch.zeros_like(x).index_add_(0, self.a0, x[self.a1]).index_add_(0, self.a1, x[self.a0])
            x = .5 * x + .5 * s / self.degre[:, None]
        return x.cpu().numpy()

    def rasterise(self, x, y, z, w, res):
        """x, y en pixels ; w = profondeur (perspective). Renvoie numero de triangle + 1 et poids des sommets."""
        p = torch.stack([(2 * (x - .5) / (res - 1) - 1) * w, (2 * (y - .5) / (res - 1) - 1) * w, z * w, w], 1)
        return rasteriseur.rasterize(p.float()[None], self.ft, (res, res))

    def interp(self, att, fi, ba, m, soude=True):
        att = tt(att[self.soude] if soude else att)
        return (att[self.ft[fi[m].long() - 1]] * ba[m][..., None]).sum(1)

    def rendu(self, vue, base):
        """Le modele vu par la camera : masque, profondeur, image simplement eclairee, position et orientation de chaque pixel."""
        x, y, d = vue.projette(tt(self.pos[self.soude], torch.float64))
        pres, loin = max(float(d.min()), .05) * .9, float(d.max()) * 1.1
        z = (loin + pres) / (loin - pres) - 2 * loin * pres / ((loin - pres) * d)
        fi, ba = self.rasterise(x, y, z, d, RES)
        if base is None:
            return fi.cpu().numpy()
        m = fi > 0
        n = self.interp(self.nor, fi, ba, m) @ tt(vue.c2w[:3, :3])
        n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-9)
        uv = self.interp(self.uv, fi, ba, m, soude=False)
        t = base.shape[0]
        c = lit(base, uv[:, 0] * t, (1 - uv[:, 1]) * t)
        c = c * (.35 + .65 * (n @ tt([.25, .55, .8])).clamp(0, 1))[:, None]
        prof = torch.full((RES, RES), 1e3, device=DEV)
        prof[m] = self.interp(d[:, None].cpu().numpy(), fi, ba, m, soude=False)[:, 0]
        image, pts, nor = (torch.zeros(RES, RES, 3, device=DEV) for _ in range(3))
        image[m], pts[m], nor[m] = c, self.interp(self.pos, fi, ba, m), n
        return tuple(a.cpu().numpy() for a in (m, prof, image, pts, nor))


# ---------------------------------------------------------------- reconnaissance des details (RAFT)

_raft = {}


def raft(a, b, dossier):
    """Deplacement de chaque pixel de a vers b."""
    if not _raft:
        from torchvision.models.optical_flow import raft_large
        chemin = os.path.join(dossier, os.path.basename(RAFT_URL))
        if not os.path.exists(chemin):
            os.makedirs(dossier, exist_ok=True)
            dit(tr("telechargement de RAFT (21 Mo, une seule fois)", "downloading RAFT (21 MB, only once)"))
            with urllib.request.urlopen(RAFT_URL, timeout=60) as r:
                octets = r.read()
            if not hashlib.sha256(octets).hexdigest().startswith(RAFT_SHA):
                raise RuntimeError(tr("fichier RAFT abime ou incomplet", "RAFT file damaged or incomplete"))
            with open(chemin + ".part", "wb") as f:
                f.write(octets)
            os.replace(chemin + ".part", chemin)
        reseau = raft_large(weights=None)
        reseau.load_state_dict(torch.load(chemin, map_location="cpu", weights_only=True))
        _raft["reseau"] = reseau.to(DEV).eval()
    a, b = (tt(z).permute(2, 0, 1)[None] * 2 - 1 for z in (a, b))
    with torch.inference_mode():
        return _raft["reseau"](a, b, num_flow_updates=20)[-1][0].permute(1, 2, 0).cpu().numpy()


def motifs(image, m, s=40):
    """Motifs seuls, en gris : l'eclairage general est retire pour que rendu et photo se ressemblent."""
    l = image.mean(-1) * 255
    p = flou(m, s) + 1e-3
    moy = flou(l * m, s) / p
    ecart = np.sqrt(np.maximum(flou((l - moy) ** 2 * m, s) / p, 9))
    g = np.clip(128 + 45 * (l - moy) / ecart * m, 0, 255).astype(np.uint8).astype(np.float32) / 255
    return np.repeat(g[..., None], 3, 2)


SYMETRIQUE = .5  # part de la surface qui doit avoir son pendant (personnages : .7 a .85 ; paire de chaussures de biais : .25)
GX, GY = np.meshgrid(np.arange(RES, dtype=np.float32), np.arange(RES, dtype=np.float32))


def suit(im, fl):
    return cv2.remap(np.asarray(im, np.float32), GX + fl[..., 0].astype(np.float32), GY + fl[..., 1].astype(np.float32), cv2.INTER_LINEAR)


def _flux(a, b, m, vue, maxi, dossier, petit=512):
    a, b = (cv2.resize(z.astype(np.float32), (petit, petit), interpolation=cv2.INTER_AREA) for z in (a, b))
    aller, retour = (cv2.resize(z, (RES, RES), interpolation=cv2.INTER_LINEAR) * (RES / petit) for z in (raft(a, b, dossier), raft(b, a, dossier)))
    n = np.linalg.norm(aller, axis=-1)
    ok = (np.linalg.norm(aller + suit(retour, aller), axis=-1) < 3 + .05 * n) & (n < maxi) & m & (suit(vue.masque, aller) > .9)
    return aller, ok


def flux(image, nor, m, vue, maxi, dossier, partiel=False, petit=512):
    """Deplacement rendu -> photo, et masque des pixels fiables (aller et retour se rejoignent). Deux comparaisons qui se
    completent : les couleurs, et le relief, que ni l'eclairage ni les reflets ne changent."""
    # image deposee qui ne couvre qu'une partie de l'objet : la photo est cachee aux memes endroits, avec un peu de marge
    ici = vue.masque & (cv2.dilate(m.astype(np.uint8), np.ones((31, 31))) > 0) if partiel else vue.masque
    f, ok = _flux(motifs(image, m), motifs(vue.image * ici[..., None], ici), m, vue, maxi, dossier, petit)
    if vue.relief is None:
        return f, ok
    photo = cv2.resize(vue.relief, (RES, RES), interpolation=cv2.INTER_AREA)
    f2, ok2 = _flux((nor * .5 + .5) * m[..., None], (photo * .5 + .5) * ici[..., None], m, vue, maxi, dossier, petit)
    loin = np.linalg.norm(f - f2, axis=-1) > 4
    r = np.where((ok & ok2)[..., None], (f + f2) / 2, np.where(ok[..., None], f, f2))
    sur = ((ok | ok2) & ~(ok & ok2 & loin)).astype(np.float32)
    poids = flou(sur, 20)[..., None]
    autour = flou(r * sur[..., None], 20) / (poids + 1e-4)  # en desaccord : celui qui suit le mouvement general
    mieux = np.where((np.linalg.norm(f - autour, axis=-1) < np.linalg.norm(f2 - autour, axis=-1))[..., None], f, f2)
    return np.where((ok & ok2 & loin)[..., None], mieux, r).astype(np.float32), (ok | ok2) & ((sur > 0) | (poids[..., 0] > .05))


def recouvrement(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


# ---------------------------------------------------------------- etape 1 : cameras

def affine_camera(mod, vue, base, dossier, tours=3):
    """Affine position, orientation et champ de la camera a partir des points reconnus."""
    for k in range(tours):
        m, _, image, pts, nor = mod.rendu(vue, base)
        fl, ok = flux(image, nor, m, vue, 90 - 15 * k, dossier)
        yy, xx = np.where(ok)
        if len(xx) < 3000:
            return f"{vue.nom} : trop peu de points reconnus ({len(xx)}), camera gardee"
        s = np.random.default_rng(k).choice(len(xx), min(12000, len(xx)), replace=False)
        yy, xx = yy[s], xx[s]
        p3, p2 = pts[yy, xx].astype(np.float64), np.stack([xx + .5 + fl[yy, xx, 0], yy + .5 + fl[yy, xx, 1]], 1).astype(np.float64)
        G = np.diag([1., -1, -1])
        Rc = G @ vue.c2w[:3, :3].T
        tc = -Rc @ vue.c2w[:3, 3]
        mieux = None
        for zf in (.88, .94, 1., 1.06, 1.12) if k == 0 else (.96, .98, 1., 1.02, 1.04):
            f = vue.focale * zf
            K = np.array([[f, 0, RES / 2], [0, f, RES / 2], [0, 0, 1]])
            ok2, rv, tv, bons = cv2.solvePnPRansac(p3, p2, K, None, cv2.Rodrigues(Rc)[0], tc.reshape(3, 1) * np.array([[1], [1], [zf]]), True, 200, 5.0)
            if not ok2 or bons is None or len(bons) < 200:
                continue
            bons = bons[:, 0]
            rv, tv = cv2.solvePnPRefineLM(p3[bons], p2[bons], K, None, rv, tv)
            e = np.linalg.norm(cv2.projectPoints(p3, rv, tv, K, None)[0][:, 0] - p2, axis=1)
            Rn = cv2.Rodrigues(rv)[0]
            essai = Vue.__new__(Vue)
            essai.__dict__.update(vue.__dict__)
            essai.c2w = np.eye(4)
            essai.c2w[:3, :3], essai.c2w[:3, 3] = (G @ Rn).T, (-Rn.T @ tv)[:, 0]
            essai.fov = 2 * math.degrees(math.atan(RES / 2 / f))
            if np.linalg.norm(essai.c2w[:3, 3] - vue.c2w[:3, 3]) > .5:
                continue
            sil = recouvrement(mod.rendu(essai, base)[0], vue.masque)
            note = np.minimum(e, 8).mean() + 80 * (1 - sil)
            if mieux is None or note < mieux[0]:
                mieux = (note, essai, sil, len(bons) / len(s))
        avant = recouvrement(m, vue.masque)
        if mieux is None or mieux[2] < avant - .012:
            return f"{vue.nom} : camera gardee (contour {avant:.3f})"
        vue.c2w, vue.fov = mieux[1].c2w, mieux[1].fov
    return f"{vue.nom} : {mieux[3]:.0%} des points concordent, contour {mieux[2]:.3f}, champ {vue.fov:.1f}"


def recale(mod, vues, base, dossier, tours=3):
    """Appareils photo connus : c'est le modele qu'on deplace, tourne et agrandit d'un bloc pour qu'il se pose sur les photos."""
    for k in range(tours):
        A, b, c = [], [], (mod.pos.min(0) + mod.pos.max(0)) / 2
        for vue in vues:
            m, _, image, pts, nor = mod.rendu(vue, base)
            fl, ok = flux(image, nor, m, vue, 90 - 25 * k, dossier)
            yy, xx = np.where(ok)
            if len(xx) < 500:
                continue
            s = np.random.default_rng(k).choice(len(xx), min(6000, len(xx)), replace=False)
            P = pts[yy[s], xx[s]].astype(np.float64)
            R, f = vue.c2w[:3, :3], vue.focale
            q = (P - vue.c2w[:3, 3]) @ R
            d = -q[:, 2:]
            for axe, signe, u in ((0, 1, fl[yy[s], xx[s], 0]), (1, -1, fl[yy[s], xx[s], 1])):
                J = signe * f * (R[:, axe] / d + q[:, axe:axe + 1] / d ** 2 * R[:, 2])  # effet en pixels d'un deplacement du point
                A.append(np.concatenate([J, np.cross(P - c, J), (J * (P - c)).sum(1, keepdims=True)], 1))
                b.append(u)
        if not A:
            return "trop peu de points reconnus, modele laisse en place"
        A, b, x = np.concatenate(A), np.concatenate(b).astype(np.float64), np.zeros(7)
        for sigma in (40, 20, 10, 6, 4, 4):  # les correspondances aberrantes perdent leur poids
            w = 1 / (1 + ((A @ x - b) / sigma) ** 2)
            x = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ b)
        mod.pos = c + x[:3] + (1 + x[6]) * (mod.pos - c) @ cv2.Rodrigues(x[3:6])[0].T
        mod.normales()
    return (f"modele pose sur les photos, ecart median {np.median(np.abs(A @ x - b)):.1f} px, contours "
            + str([round(recouvrement(mod.rendu(v, base)[0], v.masque), 3) for v in vues]))


# ---------------------------------------------------------------- etape 2 : surface

def entre_photos(mod, vues, base, maxi, dossier, petit=512):
    """Appareils connus : chaque photo est deposee sur le modele, regardee depuis l'appareil d'a cote et comparee a sa photo. Le decalage
    dit de combien la surface est trop pres ou trop loin. Observations pour aligne() : la ou le point est vu dans une photo il doit
    rester, dans l'autre il doit glisser."""
    obs, rendus = [], [mod.rendu(v, base) for v in vues]
    p, nor = mod.pos, mod.nor

    def voit(k):  # sommets vus par l'appareil k : position, visibilite, effet d'un petit deplacement
        vue, prof = vues[k], rendus[k][1]
        x, y, d = vue.projette(p)
        vers = vue.c2w[:3, 3] - p
        cosv = (nor * vers).sum(1) / np.linalg.norm(vers, axis=1)
        xi, yi = np.clip(x.astype(int), 0, RES - 1), np.clip(y.astype(int), 0, RES - 1)
        R, f = vue.c2w[:3, :3], vue.focale
        q = (p - vue.c2w[:3, 3]) @ R
        jx = f * (R[:, 0] / d[:, None] + (q[:, 0] / d ** 2)[:, None] * R[:, 2])
        jy = -f * (R[:, 1] / d[:, None] + (q[:, 1] / d ** 2)[:, None] * R[:, 2])
        return x, y, xi, yi, (np.abs(d - prof[yi, xi]) < .008) * rampe(cosv, .15, .5), jx, jy

    sommets = [voit(k) for k in range(len(vues))]
    for k, vue in enumerate(vues):
        m, pts, nk = rendus[k][0], rendus[k][3], rendus[k][4]
        for j, autre in enumerate(vues):
            angle = float(vue.c2w[:3, 2] @ autre.c2w[:3, 2])
            if j <= k or angle < math.cos(math.radians(92)):  # au-dela, elles ne montrent plus rien en commun
                continue
            P = tt(pts[m])
            x, y, d = autre.projette(P)
            vers = tt(autre.c2w[:3, 3]) - P
            n = tt(nk[m]) @ tt(vue.c2w[:3, :3]).T
            vu = ((d - lit_proche(tt(rendus[j][1]), x, y)).abs() < .012) & ((n * vers).sum(1) / vers.norm(dim=1) > .2)
            if int(vu.sum()) < 2000:
                continue
            image, relief_j, mj = np.zeros((RES, RES, 3), np.float32), np.zeros((RES, RES, 3), np.float32), np.zeros((RES, RES), bool)
            h = autre.hd.shape[0] / RES
            yy, xx = np.where(m)
            v = vu.cpu().numpy()
            image[yy[v], xx[v]] = lit(tt(autre.hd), x[vu] * h, y[vu] * h).cpu().numpy()
            mj[yy[v], xx[v]] = True
            if autre.relief is not None:
                g = autre.relief.shape[0] / RES
                relief_j[yy[v], xx[v]] = (lit(tt(autre.relief), x[vu] * g, y[vu] * g) @ tt(autre.c2w[:3, :3]).T @ tt(vue.c2w[:3, :3])).cpu().numpy()
            fl, ok = flux(image, relief_j, mj, vue, maxi, dossier, partiel=True, petit=petit)
            xk, yk, xi, yi, wk, jxk, jyk = sommets[k]
            _, _, _, _, wj, jxj, jyj = sommets[j]
            w = wk * wj * np.clip(flou(ok, 2)[yi, xi] * 1.5 - .5, 0, 1)
            i = np.where(w > .01)[0]
            u = lit(tt(fl), tt(xk[i]), tt(yk[i])).cpu().numpy()
            f64 = lambda a: tt(a, torch.float64)
            o = tt(i, torch.int64)
            obs.append((o, f64(jxk[i]), f64(jyk[i]), f64(u[:, 0]), f64(u[:, 1]), f64(w[i])))
            obs.append((o, f64(jxj[i]), f64(jyj[i]), f64(u[:, 0] * 0), f64(u[:, 0] * 0), f64(w[i])))
    return obs


def aligne(mod, vues, base, souplesse, maxi, dossier, rayon=0., paires=0):
    """Deplacement doux de la surface : chaque point reconnu est tire vers sa place dans la photo, le contour vers
    celui de la photo, et les voisins suivent. Moindres carres robustes, resolus par gradient conjugue.
    paires : comparer les photos entre elles, a cette finesse (en pixels), plutot qu'aux couleurs generees (cf. entre_photos)."""
    p, nor, n = mod.pos, mod.nor, len(mod.pos)
    f64 = lambda a: tt(a, torch.float64)
    obs = entre_photos(mod, vues, base, maxi, dossier, paires) if paires else []
    for vue in vues:
        m, prof, image, _, relief_vu = mod.rendu(vue, base)
        if not paires:
            fl, ok = flux(image, relief_vu, m, vue, maxi, dossier)
        x, y, d = vue.projette(p)
        R, f = vue.c2w[:3, :3], vue.focale
        q = (p - vue.c2w[:3, 3]) @ R
        xi, yi = np.clip(x.astype(int), 0, RES - 1), np.clip(y.astype(int), 0, RES - 1)
        vers = vue.c2w[:3, 3] - p
        cosv = (nor * vers).sum(1) / np.linalg.norm(vers, axis=1)

        def derivees(i):  # effet, en pixels, d'un petit deplacement 3D du point i
            return (f * (R[:, 0][None] / d[i, None] + (q[i, 0] / d[i] ** 2)[:, None] * R[:, 2][None]),
                    -f * (R[:, 1][None] / d[i, None] + (q[i, 1] / d[i] ** 2)[:, None] * R[:, 2][None]))

        # points de la surface reconnus dans la photo
        if not paires:
            w = (np.abs(d - prof[yi, xi]) < .008) * rampe(cosv, .1, .5) * np.clip(flou(ok, 2)[yi, xi] * 1.5 - .5, 0, 1)
            i = np.where(w > .01)[0]
            u = lit(tt(fl), tt(x[i]), tt(y[i])).cpu().numpy()
            jx, jy = derivees(i)
            obs.append((tt(i, torch.int64), f64(jx), f64(jy), f64(u[:, 0]), f64(u[:, 1]), f64(w[i])))
        # points du contour : tires perpendiculairement au contour de la photo
        phi = (distance_transform_edt(~vue.masque) - distance_transform_edt(vue.masque)).astype(np.float32)
        gy, gx = np.gradient(flou(phi, 1))
        dedans = distance_transform_edt(m)
        h = np.where((np.abs(d - prof[yi, xi]) < .02) & (dedans[yi, xi] < 2) & (np.abs(phi[yi, xi]) < 14) & (cosv < .45)
                     & (xi > 3) & (yi > 3) & (xi < RES - 4) & (yi < RES - 4))[0]
        gxh, gyh = gx[yi[h], xi[h]], gy[yi[h], xi[h]]
        lg = np.sqrt(gxh ** 2 + gyh ** 2) + 1e-6
        nc = nor[h] @ R
        sens = (nc[:, 0] * gxh - nc[:, 1] * gyh) / lg / (np.linalg.norm(nc[:, :2], axis=1) + 1e-6)
        k = (sens > .6) & (lg > .5)
        h, gxh, gyh, lg = h[k], gxh[k], gyh[k], lg[k]
        jx, jy = derivees(h)
        jn = (jx * gxh[:, None] + jy * gyh[:, None]) / lg[:, None]
        zero = np.zeros(len(h))
        obs.append((tt(h, torch.int64), f64(jn), f64(jn * 0), f64(-phi[yi[h], xi[h]] - .8), f64(zero), f64(zero + 1)))
    lam, mu = souplesse * 9e5, 9e5 * 2e-4
    D = torch.zeros(n, 3, device=DEV, dtype=torch.float64)
    for tour in range(4):  # les correspondances aberrantes perdent leur poids a chaque tour
        A = torch.zeros(n, 3, 3, device=DEV, dtype=torch.float64)
        b = torch.zeros_like(D)
        for i, jx, jy, ux, uy, w in obs:
            if tour:
                r2 = ((jx * D[i]).sum(1) - ux) ** 2 + ((jy * D[i]).sum(1) - uy) ** 2
                w = w / (1 + r2 / (24, 12, 6)[tour - 1] ** 2) ** 2
            A.index_add_(0, i, w[:, None, None] * (jx[:, :, None] * jx[:, None] + jy[:, :, None] * jy[:, None]))
            b.index_add_(0, i, w[:, None] * (jx * ux[:, None] + jy * uy[:, None]))

        def produit(z):
            t = (z[mod.a0] - z[mod.a1]) * lam
            return (torch.einsum("nij,nj->ni", A, z) + mu * z).index_add_(0, mod.a0, t).index_add_(0, mod.a1, -t)

        pre = 1 / (torch.diagonal(A, dim1=1, dim2=2) + (lam * mod.degre + mu)[:, None])
        r = b - produit(D)
        z = r * pre
        dirn, rz, but = z.clone(), (r * z).sum(), 1e-5 * float(b.norm())
        for k in range(3000):
            Ap = produit(dirn)
            pas = rz / (dirn * Ap).sum()
            D += pas * dirn
            r -= pas * Ap
            if k % 20 == 0 and float(r.norm()) < but:
                break
            z = r * pre
            rz, avant = (r * z).sum(), rz
            dirn = z + rz / avant * dirn
    D = D.cpu().numpy()
    if not np.isfinite(D).all():
        return "sans solution, surface gardee"
    if rayon:
        # le meme deplacement pour tout ce qui se touche dans l'espace, dessus et dessous d'une plaque compris : sinon la surface
        # se cabosse, les bords droits ondulent et les plaques fines se traversent. Le reste est rattrape en lisant la photo (Prise)
        vu = torch.zeros(n, device=DEV, dtype=torch.float64)
        for i, jx, jy, ux, uy, w in obs:
            vu.index_add_(0, i, w)
        D = champ(p, D, .03 + vu.clamp(max=1).cpu().numpy(), rayon)
    mod.pos = p + D
    mod.normales()
    lg = np.linalg.norm(D, axis=1)
    return f"deplacement median {np.median(lg):.4f}, 95 % < {np.percentile(lg, 95):.4f}"


# ---------------------------------------------------------------- etape 3 : details et symetrie

def lis_relief(prises, P, N):
    """Orientation de la surface lue sur chaque image aux points P (repere de l'objet), avec poids et cosinus."""
    lus = [(p.vue, p(P, N, im)) for p, im in prises]
    return [(relief.unite(n @ tt(v.c2w[:3, :3]).T), w, c) for v, (n, w, c) in lus]


def tangentes(mod):
    """Sens de la texture (droite, puis haut) sur la surface, a chaque sommet du fichier."""
    p, uv, f = tt(mod.pos[mod.soude]), tt(mod.uv), mod.ft
    e, d = p[f[:, 1:]] - p[f[:, :1]], uv[f[:, 1:]] - uv[f[:, :1]]
    det = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
    sens = torch.where(det < 0, -1., 1.)[:, None]
    x = relief.unite((e[:, 0] * d[:, 1, 1:] - e[:, 1] * d[:, 0, 1:]) * sens)
    aire = torch.linalg.cross(e[:, 0], e[:, 1]).norm(dim=1, keepdim=True)
    r = torch.zeros(len(p), 4, device=DEV).index_add_(0, f.reshape(-1), (torch.cat([x, sens], 1) * aire).repeat_interleave(3, 0))
    return torch.cat([relief.unite(r[:, :3]), torch.where(r[:, 3:] < 0, -1., 1.)], 1)


def surface(mod):
    return relief.Surface(mod.pos, mod.fs, DEV)


def rebouche(mod, vues, base, large=30, mince=.0025, profond=.12):
    """La sculpture perce ses propres petits trous, a cote de ceux des photos : on les verrait en double. Vus de chaque appareil, les
    creux etroits et ronds sont ramenes au niveau de leur bord ; les vrais seront graves puis peints d'apres les photos."""
    ovale = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    total, mod.tendus = 0, np.zeros(len(mod.pos), bool)
    for vue in (*vues, *vues):
        m, prof = mod.rendu(vue, base)[:2]
        z = np.where(m, prof, prof[m].max() + .5).astype(np.float32)
        trou = (z - cv2.morphologyEx(z, cv2.MORPH_OPEN, ovale(large + 1)) > mince) & m
        trou = cv2.morphologyEx(trou.astype(np.uint8), cv2.MORPH_OPEN, ovale(5))  # sans les rainures qui en partent
        n, noms, boites, _ = cv2.connectedComponentsWithStats(trou)
        px, py, d = vue.projette(mod.pos)
        oeil, choix, but = vue.c2w[:3, 3], np.zeros(len(mod.pos), bool), mod.pos.copy()
        for k in range(1, n):
            x, y, l, h, aire = boites[k]
            if max(l, h) > large + 2 or min(l, h) < .4 * max(l, h) or aire < 20:
                continue
            x0, y0, x1, y1 = max(x - 9, 0), max(y - 9, 0), min(x + l + 9, RES), min(y + h + 9, RES)
            ici = cv2.dilate((noms[y0:y1, x0:x1] == k).astype(np.uint8), ovale(11)) > 0
            zl, autour = z[y0:y1, x0:x1].copy(), (cv2.dilate(ici.astype(np.uint8), ovale(5)) > 0) & ~ici
            if not autour.any() or not m[y0:y1, x0:x1][ici | autour].all():
                continue
            # le bord doit tenir dans un plan, meme penche : sinon c'est un jour entre deux objets, pas un trou
            gy, gx = np.mgrid[y0:y1, x0:x1]
            G = np.stack([gx - x, gy - y, np.ones_like(gx)], -1).astype(np.float64)
            plan = (G @ np.linalg.lstsq(G[autour], zl[autour], rcond=None)[0]).astype(np.float32)
            if np.abs(zl - plan)[autour].max() > .022 or (zl - plan)[ici].max() > profond:
                continue
            fond, plat = zl.copy(), zl.copy()
            plat[ici] = plan[ici]
            for _ in range(200):  # couvercle : la surface du bord, prolongee
                plat[ici] = cv2.blur(plat, (3, 3))[ici]
            i = np.where((px > x0) & (px < x1 - 1) & (py > y0) & (py < y1 - 1))[0]
            u, v = (px[i] - x0).astype(int), (py[i] - y0).astype(int)
            fond = cv2.dilate(fond, ovale(7))
            pris = ici[v, u] & (d[i] > plat[v, u] - .003) & (d[i] < fond[v, u] + .003)
            i, u, v = i[pris], u[pris], v[pris]
            if len(i) < 4:
                continue
            but[i] = oeil + (mod.pos[i] - oeil) * (plat[v, u] / d[i])[:, None]
            choix[i], total = True, total + 1
        if not choix.any():
            continue
        s = surface(mod)
        a, b = s.a.cpu().numpy(), s.b.cpu().numpy()
        # le fond cache d'un trou, coupe du reste par les sommets deja choisis, suit le mouvement
        g = ~choix[a] & ~choix[b]
        _, bloc = connected_components(coo_matrix((np.ones(g.sum()), (a[g], b[g])), shape=(len(choix),) * 2), directed=False)
        ilot = ~choix & (np.bincount(bloc)[bloc] < 150)
        ilot &= np.isin(bloc, bloc[np.concatenate([a[choix[b]], b[choix[a]]])])  # et seulement s'il touche un trou
        s.p = tt(but)
        s.tend(tt(choix | ilot, torch.bool), 150)
        mod.tendus |= choix | ilot
        mod.pos = s.p.cpu().numpy().astype(np.float64)
        mod.normales()
    return f"{total} petits trous de la sculpture rebouches"


def repasse(mod, tours=25):
    """Les triangles tasses la ou un trou a ete rebouche se plissent quand on grave : la peau y est lissee."""
    if mod.tendus.any():
        s = surface(mod)
        s.tend(tt(mod.tendus, torch.bool), tours)
        mod.pos = s.p.cpu().numpy().astype(np.float64)
        mod.normales()


def separe(mod, couples):
    """Rend leur epaisseur aux plaques minces qui se traversent (cf. relief.Surface.demele)."""
    s = surface(mod)
    s.demele(couples)
    mod.pos = s.p.cpu().numpy().astype(np.float64)
    mod.normales()


def cisele(mod, vues, base, r, dossier):
    """Grave les details des images et equilibre les deux cotes. Renvoie la symetrie (None si l'objet n'en a pas)."""
    s, sym = relief.Surface(mod.pos, mod.fs, DEV), None
    if r["symetrie"]:
        plan, part = relief.cherche_plan(s)
        dit(f"symetrie : {part:.0%} de la surface a son pendant en face", "" if part > SYMETRIQUE else "(pas assez, rien n'est change)")
        if part > SYMETRIQUE:
            sym = relief.Symetrie(s, plan, mod.couleurs(base))
    prises = [(Prise(mod, v, base, dossier, fondu=False), tt(v.relief)) for v in vues if v.relief is not None] if r["details"] else []

    if prises or sym:
        dit("details :", relief.sculpte(s, (lambda P, N: lis_relief(prises, P, N)) if prises else None, sym, gain=r["details"]))
        mod.pos = s.p.cpu().numpy().astype(np.float64)
        mod.normales()
    if sym:
        sym.cale(s)
    return sym


# ---------------------------------------------------------------- etape 4 : couleurs

class Prise:
    """Ce qu'une vue apporte a la texture : pour des points 3D quelconques, ou lire la couleur et quel poids lui donner."""

    def __init__(self, mod, vue, base, dossier, fondu=True):
        self.vue = vue
        m, prof, image, _, nor = mod.rendu(vue, base)
        if vue.connu:  # la surface est deja a sa place : on lit la photo tout droit
            aller, ok = np.zeros((RES, RES, 2), np.float32), m & vue.masque
        else:
            aller, ok = flux(image, nor, m, vue, 40, dossier)
        moyen = lambda o, s: flou(aller * o[..., None], s) / (flou(o, s) + 1e-4)[..., None]
        large = moyen(ok.astype(np.float32), 12)  # tendance generale : ecarte les correspondances isolees
        o1 = (ok & (np.linalg.norm(aller - large, axis=-1) < 6)).astype(np.float32)
        k = np.clip(flou(o1, 4) * 1.5, 0, 1)[..., None]
        self.flot = tt(moyen(o1, 4) * k + moyen(o1, 14) * (1 - k))
        # profondeur vue PAR la photo : ce qui est cache derriere un premier plan n'en prend pas la couleur
        zp = np.full((RES, RES), 1e3, np.float32)
        yy, xx = np.where(ok)
        np.minimum.at(zp, (np.clip((yy + aller[yy, xx, 1]).round().astype(int), 0, RES - 1),
                           np.clip((xx + aller[yy, xx, 0]).round().astype(int), 0, RES - 1)), prof[yy, xx])
        self.zp = tt(cv2.erode(zp, np.ones((5, 5))))
        pc = np.where(m, prof, prof[m].max() + .5).astype(np.float32)
        pc = cv2.morphologyEx(pc, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        saut = (cv2.dilate(pc, np.ones((3, 3))) - cv2.erode(pc, np.ones((3, 3)))) > .035
        # un objet qui passe devant (bouclier) n'a jamais tout a fait la meme place dans la photo : son bord se retrouverait peint
        # sur ce qui est derriere (ventre). Tout pres on s'en ecarte ; un peu plus loin, il faut avoir reconnu la surface
        pf, derriere = np.where(m, prof, 1e3).astype(np.float32), np.full((RES, RES), DOUTE + 4., np.float32)
        devant, rond = pf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        for k in range(4, DOUTE + 1, 4):  # de proche en proche : un grand rond d'un coup serait vingt fois plus long
            devant = cv2.erode(devant, rond)
            derriere[(prof - devant > .03 + .002 * k) & m & (derriere > DOUTE)] = k
        derriere = tt(flou(derriere, 2))
        sur = tt(np.clip(flou(o1, 3) * 1.5, 0, 1))
        if vue.connu and fondu:  # couleurs : deux photos n'ont pas les memes reflets, un passage brusque de l'une a l'autre laisse une tache claire
            k = rampe(derriere, MARGE * .5, DOUTE)
            self.degage = k * k * (3 - 2 * k)
        else:
            self.degage = torch.maximum(rampe(derriere, DOUTE - 12, DOUTE), rampe(derriere, MARGE * .5, MARGE) * rampe(sur, .4, .9))
        self.bord, self.bord_photo = tt(distance_transform_edt(~saut & m)), tt(distance_transform_edt(vue.masque))
        self.prof, self.hd = tt(prof), tt(vue.hd)
        self.bilan = (f"{vue.nom} : decalage median {np.median(np.linalg.norm(aller, axis=-1)[ok]) if ok.any() else 0:.1f} px, "
                      f"reconnu {ok.sum() / m.sum():.0%}, contour {recouvrement(m, vue.masque):.3f}")

    def __call__(self, P, N, image=None):
        """Couleur lue dans la photo, poids (0 = rien a en tirer) et cosinus d'incidence (0 la ou la photo ne sert pas)."""
        x, y, d = self.vue.projette(P)
        f = lit(self.flot, x, y)
        xs, ys = x + f[:, 0], y + f[:, 1]
        vers = tt(self.vue.c2w[:3, 3]) - P
        cosv = (N * vers).sum(1) / vers.norm(dim=1)
        cadre = ((x > 2) & (x < RES - 2) & (y > 2) & (y < RES - 2)).float()
        # visible sur le modele, puis dans la photo ? Reponses graduelles (part des pixels voisins d'accord) : un oui ou non donnerait
        # des bords en dents de scie
        c = cosv.clamp(.1, 1)
        pente = (1 - c * c).sqrt() / c * d * 2 * math.tan(math.radians(self.vue.fov) / 2) / RES
        part = lambda test: sum(test(r, r * math.cos(a), r * math.sin(a)).float() for r, a in AUTOUR) / len(AUTOUR)
        vis = part(lambda r, i, j: (d - lit_proche(self.prof, x + i, y + j)).abs() < .012 + r * pente)
        libre = part(lambda r, i, j: d <= lit_proche(self.zp, xs + i, ys + j) + .008 + .0025 / c + r * pente)
        utile = (cadre * rampe(vis, .5, .95) * rampe(libre, .5, .95) * rampe(lit(self.bord[..., None], x, y)[:, 0], 1.5, 8)
                 * rampe(lit(self.bord_photo[..., None], xs, ys)[:, 0], 2, 8) * lit(self.degage[..., None], x, y)[:, 0])
        im = self.hd if image is None else image
        return lit(im, xs * im.shape[1] / RES, ys * im.shape[0] / RES), utile * rampe(cosv, .12, .65), utile * cosv


def etends(X, sources, valeurs, cibles, sigma, k=32, rappel=0.):
    """Moyenne des valeurs des sources proches (distance dans X) ; tend vers 0 loin des sources si rappel > 0."""
    k = min(k, len(sources))
    d, i = cKDTree(X[sources]).query(X[cibles], k=k, workers=-1)
    d, i = d.reshape(len(cibles), k), i.reshape(len(cibles), k)
    w = np.exp(-.5 * (d / sigma) ** 2) + 1e-12
    return ((valeurs[i] * w[..., None]).sum(1) / (w.sum(1) + rappel * k)[:, None]).astype(np.float32)


def champ(p, D, poids, rayon):
    """Deplacements D moyennes dans l'espace (rayon en unites du modele), sur une grille : rapide, et continu partout."""
    pas = rayon * .5
    lo = p.min(0) - 4 * rayon
    dims = np.ceil((p.max(0) + 4 * rayon - lo) / pas).astype(int) + 1
    q = tt((p - lo) / pas)
    b, f = q.floor().long(), q - q.floor()
    v = tt(np.concatenate([D * poids[:, None], poids[:, None]], 1))
    dx, dy, dz = (int(z) for z in dims)
    coins = [(torch.tensor([i, j, k], device=DEV), ((f[:, 0] if i else 1 - f[:, 0]) * (f[:, 1] if j else 1 - f[:, 1]) * (f[:, 2] if k else 1 - f[:, 2]))[:, None])
             for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    ou = lambda c: (b[:, 0] + c[0]) * dy * dz + (b[:, 1] + c[1]) * dz + b[:, 2] + c[2]
    g = torch.zeros(dx * dy * dz, 4, device=DEV)
    for c, w in coins:
        g.index_add_(0, ou(c), v * w)
    g = g.T.reshape(4, 1, dx, dy, dz)
    noyau = torch.exp(-.5 * (torch.arange(-6, 7, device=DEV) * pas / rayon) ** 2)
    noyau = noyau / noyau.sum()
    for axe in range(3):
        forme = [1, 1, 1, 1, 1]
        forme[2 + axe] = 13
        bord = [0, 0, 0]
        bord[axe] = 6
        g = nnf.conv3d(g, noyau.reshape(forme), padding=bord)
    g = g.reshape(4, -1).T
    s = sum(g[ou(c)] * w for c, w in coins)
    return (s[:, :3] / s[:, 3:].clamp(min=1e-9)).cpu().numpy().astype(np.float64)


def accord_local(X, sources, ecarts, sigma=.04, k=32, tolerance=.2):
    """Correction des zones jamais vues d'apres les zones vues voisines : l'avis de la majorite, pas la moyenne. A la limite de deux
    matieres (rouge genere, lacet noir sur la photo), quelques ecarts aberrants donneraient une tache verte ou rose. Sans majorite
    nette, seule la clarte est corrigee."""
    d, i = cKDTree(X[sources]).query(X, k=k, workers=-1)
    w = np.exp(-.5 * (d / sigma) ** 2).astype(np.float32) + 1e-12
    r = np.zeros((len(X), 3), np.float32)
    for z in range(0, len(X), 100000):
        v, p = ecarts[i[z:z + 100000]], w[z:z + 100000]
        m = np.median(v, 1)
        for _ in range(4):
            u = p * (np.exp(-.5 * ((v - m[:, None]) ** 2).sum(2) / tolerance ** 2) + 1e-9)
            m = (v * u[..., None]).sum(1) / u.sum(1, keepdims=True)
        accord = np.clip((u.sum(1) / p.sum(1) - .25) / .25, 0, 1)[:, None]
        clarte = m.mean(1, keepdims=True)
        r[z:z + 100000] = clarte + (m - clarte) * accord
    return r


def meme_matiere(genere, metal, vus, ecarts, poids, sigma=.12, tolerance=.25):
    """Aspect de chaque matiere d'apres les endroits ou la photo la montre, pour la finir pareil la ou la photo ne montre rien :
    une assise orange le reste jusqu'au bout, une armure n'est pas rosee devant et chromee derriere.
    Matiere = couleur generee et metal semblables. Renvoie l'ecart photo / couleur generee, et a quel point la matiere a ete vue
    (0 a 1). Si l'ecart varie trop, on n'y touche pas ; sauf pour le metal, ou ce sont les reflets qui varient."""
    cles, inverse = np.unique(np.round(np.concatenate([genere / .04, metal[:, None] / .1], 1)).astype(int), axis=0, return_inverse=True)
    c, m0 = cles[:, :3] * .04, cles[:, 3] * .1
    r, vue = np.zeros((len(cles), 3), np.float32), np.zeros((len(cles), 1), np.float32)
    ct, mt, gt, vt, et, pt = (tt(x) for x in (c, m0[:, None], genere[vus], metal[vus][None], ecarts, poids))
    for i in range(0, len(c), 256):
        z = slice(i, i + 256)
        w = torch.exp(-.5 * (torch.cdist(ct[z], gt) ** 2 / sigma ** 2 + ((mt[z] - vt) / .3) ** 2)) * pt
        n = w.sum(1, keepdim=True) + 1e-9
        m = w @ et / n
        etendue = (w @ et ** 2 / n - m ** 2).clamp(min=0).mean(1, keepdim=True).sqrt()
        v = (n / (.01 * len(vus))).clamp(0, 1)
        vue[z] = v.cpu().numpy()
        r[z] = (m * torch.exp(-(etendue / (tolerance + 2 * mt[z])) ** 2) * v).cpu().numpy()
    return r[inverse.reshape(-1)], vue[inverse.reshape(-1)]


def fusionne(L, w, angles, sur=False):
    """Couleurs des vues (en logarithme) -> une couleur : la vue la plus en face domine nettement (sur : photos parfaitement en place,
    chaque detail vient d'une seule)."""
    w = w * rampe(angles / (angles.max(0).values + 1e-6), *((.65, .92) if sur else (.45, .8)))
    wp = w ** 8
    return (L * wp[..., None]).sum(0) / (wp.sum(0)[:, None] + 1e-9), w


def adoucis(c):
    return c * c * (3 - 2 * c)


def colorie(mod, vues, base, fond, r, dossier, sym=None):
    """Texture finale (T x T x 3), part de chaque point qui vient des photos, et proximite des zones vues.
    sym : symetrie de l'objet ; ce qu'aucune photo ne montre prend alors la couleur du cote visible."""
    T, bruit = r["taille"], BRUIT
    prises = []
    for vue in vues:
        prises.append(Prise(mod, vue, base, dossier))
        dit(prises[-1].bilan)
    doux = unite(mod.etale(mod.nor, 60))
    rng = np.random.default_rng(0)

    # corrections lentes calculees aux sommets : assez fin pour de la lumiere, et bien plus leger que par pixel
    Ps, Ns = tt(mod.pos), tt(unite(.3 * mod.nor + .7 * doux))
    X = np.concatenate([mod.pos, doux * .06], 1).astype(np.float32)  # proche = meme endroit ET meme orientation
    floues = [tt(flou(p.vue.hd, 6 * p.vue.hd.shape[0] / RES)) for p in prises]
    lus = [p(Ps, Ns, f) for p, f in zip(prises, floues)]
    L, w, ang = torch.stack([(a + bruit).log() for a, _, _ in lus]), torch.stack([b for _, b, _ in lus]), torch.stack([c for _, _, c in lus])
    harmonie = np.zeros((len(vues), len(mod.pos), 3), np.float32)
    if len(vues) > 1:  # la ou deux photos voient la meme zone, chacune est ramenee vers leur moyenne
        deux = (w > .08).sum(0) >= 2
        moy = ((L * w[..., None]).sum(0) / (w.sum(0)[:, None] + 1e-9))
        for k in range(len(vues)):
            s = np.where((deux & (w[k] > .08)).cpu().numpy())[0]
            if len(s) >= 300:
                s = rng.choice(s, min(30000, len(s)), replace=False)
                u = np.where((w[k] > 0).cpu().numpy())[0]
                harmonie[k, u] = etends(X, s, (moy - L[k])[s].clamp(-.7, .7).cpu().numpy(), u, .05, 48, .02)
        L = L + tt(harmonie)
    if sym:  # les memes photos, lues de l'autre cote
        propre, wp = fusionne(L, w, ang, r["connus"])
        vers, renfort = sym.vers.cpu().numpy(), sym.force[:, 0]
        lus = [p(sym.vers, sym.reflet(Ns), f) for p, f in zip(prises, floues)]
        Lm, wm = torch.stack([(a + bruit).log() for a, _, _ in lus]), torch.stack([b for _, b, _ in lus]) * renfort
        harmonie = np.concatenate([harmonie, np.zeros_like(harmonie)])
        for k in range(len(vues)):  # ramenees a la lumiere de ce cote-ci
            s = np.where(((wp.max(0).values > .08) & (wm[k] > .08)).cpu().numpy())[0]
            if len(s) >= 300:
                s = rng.choice(s, min(30000, len(s)), replace=False)
                u = np.where((wm[k] > 0).cpu().numpy())[0]
                harmonie[len(vues) + k, u] = etends(X, s, (propre - Lm[k])[s].clamp(-.7, .7).cpu().numpy(), u, .05, 48, .02)
        manque = 1 - adoucis(np.clip(mod.etale(wp.max(0).values.cpu().numpy(), 6)[:, 0] * 1.8, 0, 1))
        renfort = (renfort.cpu().numpy() * manque).astype(np.float32)
        L, w = torch.cat([L, Lm + tt(harmonie[len(vues):])]), torch.cat([w, wm * tt(manque)])
        ang = torch.cat([ang, torch.stack([c for _, _, c in lus]) * tt(renfort)])
    fus, wf = fusionne(L, w, ang, r["connus"])
    vu = wf.max(0).values.cpu().numpy()
    lg = mod.couleurs(fond)
    tf = fond.shape[0]

    # accord des zones jamais vues : pres des zones vues, meme couleur et meme lumiere que la photo ; plus loin, chaque
    # matiere garde sa couleur generee, corrigee comme la photo la corrige ailleurs (voir meme_matiere)
    accord, proche, connue = (np.zeros((len(mod.pos), k), np.float32) for k in (3, 1, 1))
    metal = np.zeros(len(mod.pos), np.float32)
    if mod.matiere.metallicRoughnessTexture is not None:
        metal = (mod.couleurs(image_texture(mod.matiere.metallicRoughnessTexture, 1024)).exp() - bruit)[:, 2].cpu().numpy()
    s = np.where(vu > .5)[0]
    if len(s) > 300:
        ecart = (fus - lg)[s].clamp(-ECART, ECART).cpu().numpy()
        general = np.median(ecart, 0)
        general = r["teinte"] * (general - general.mean()) + r["clarte"] * general.mean()
        ech = rng.choice(len(s), min(40000, len(s)), replace=False)
        # voisin = proche ET de meme couleur generee : un cadre clair ne doit pas eclaircir le verre noir d'a cote
        local = mod.etale(accord_local(np.concatenate([X, .08 * lg.cpu().numpy()], 1), s[ech], ecart[ech]), 10)
        dist = cKDTree(mod.pos[s]).query(mod.pos, workers=-1)[0]
        proche = np.exp(-(dist / r["portee"]) ** 2)[:, None].astype(np.float32)
        ecart_matiere, matiere_vue = meme_matiere(lg.cpu().numpy(), metal, s[ech], ecart[ech], vu[s[ech]])
        connue = mod.etale(matiere_vue * metal[:, None], 12)
        loin = general + r["matiere"] * mod.etale(ecart_matiere, 12)
        accord = (local * r["accord"] * proche + loin * (1 - proche)).astype(np.float32)

    # lumiere : les grandes zones claires et sombres figees dans les photos sont attenuees
    conf = adoucis(np.clip(vu * 1.8, 0, 1))[:, None]
    final = fus.cpu().numpy() * conf + (lg.cpu().numpy() + accord) * (1 - conf)
    lum = np.log(np.exp(final) @ np.array([.2126, .7152, .0722]))[:, None].astype(np.float32)
    ech = np.where(proche[:, 0] > .5)[0]
    ech = rng.choice(ech, min(30000, len(ech)), replace=False) if len(ech) > 300 else np.arange(len(lum))
    grand = etends(X, ech, etends(X, ech, lum[ech], ech, .10, 256), np.arange(len(lum)), .03, 16)
    lumiere = ((r["lumiere"] - 1) * np.clip(grand - np.median(grand[ech]), -.8, .8) * proche).astype(np.float32)

    # details plus fins que les triangles : ils iront dans la carte de relief
    fins, grandes = [(p, tt(p.vue.relief)) for p in prises if p.vue.relief is not None] if r["details"] else [], []
    if fins:
        s = relief.Surface(mod.pos, mod.fs, DEV)
        grandes = [g.cpu().numpy() for g in relief.tendances(s, lis_relief(fins, s.p[s.f].mean(1), s.triangles()[0]), relief.RAYON)]
        droite = tangentes(mod)
        creux = torch.zeros(T, T, 4, device=DEV)

    # couleur de chaque pixel de la texture
    uv = tt(mod.uv, torch.float64)
    un = torch.ones(len(uv), device=DEV, dtype=torch.float64)
    fi, ba = mod.rasterise(uv[:, 0] % 1.0000001 * T, (1 - uv[:, 1] % 1.0000001) * T, un * 0, un, T)
    M = fi > 0
    iy, ix = torch.where(M)
    tex, part, pres, uni = torch.zeros(T, T, 3, device=DEV), *(torch.zeros(T, T, device=DEV) for _ in range(3))
    for z in torch.arange(len(iy), device=DEV).split(2_000_000):
        a, b = iy[z], ix[z]
        tri, bz = mod.ft[fi[a, b].long() - 1], ba[a, b][..., None]
        prend = lambda att: (tt(att[mod.soude])[tri] * bz).sum(1)
        P, N = prend(mod.pos), prend(unite(.3 * mod.nor + .7 * doux))
        N = N / N.norm(dim=1, keepdim=True).clamp(min=1e-9)
        lus = [p(P, N) for p in prises]
        if sym:
            Pm, Nm, k = prend(vers), sym.reflet(N), prend(renfort[:, None])[:, 0]
            lus += [(c, q * k, a_ * k) for c, q, a_ in (p(Pm, Nm) for p in prises)]
        Lz = torch.stack([(c + bruit).log() + prend(harmonie[k]) for k, (c, _, _) in enumerate(lus)])
        f, wz = fusionne(Lz, torch.stack([q for _, q, _ in lus]), torch.stack([q for _, _, q in lus]), r["connus"])
        g = (lit(fond, (b + .5) * tf / T, (a + .5) * tf / T) + bruit).log() + prend(accord)
        cz = adoucis((wz.max(0).values * 1.8).clamp(0, 1))
        tex[a, b] = ((f * cz[:, None] + g * (1 - cz[:, None]) + prend(lumiere)).exp() - bruit).clamp(0, 1)
        part[a, b], pres[a, b] = cz, torch.maximum(prend(proche)[:, 0], cz)
        uni[a, b] = prend(connue)[:, 0]
        if fins:
            n = relief.unite(prend(mod.nor))
            v, c = relief.melange(n, lis_relief(fins, P, N), [prend(g) for g in grandes], r["details"])
            if sym:
                face = sym.reflet(n)
                v2, c2 = relief.melange(face, lis_relief(fins, Pm, Nm), [prend(g[sym.j.cpu().numpy()]) for g in grandes], r["details"])
                c2 = c2 * prend(sym.force.cpu().numpy()) * (1 - c)
                v, c = v * c + sym.reflet(v2) * c2, torch.maximum(c, c2)
            x = (droite[tri] * bz).sum(1)
            haut = torch.where(x[:, 3:] < 0, -1., 1.)
            x = relief.unite(x[:, :3] - n * (x[:, :3] * n).sum(1, keepdim=True))
            v = relief.unite(v)
            creux[a, b] = torch.cat([torch.stack([(v * x).sum(1), (v * torch.linalg.cross(n, x)).sum(1) * haut[:, 0],
                                                  (v * n).sum(1).clamp(min=.2)], 1), c], 1)
    dit(f"surface couverte par les photos : {float((part[M] > .5).float().mean()):.0%}")
    return [deborde(z.reshape(T, T, -1), M).cpu().numpy().squeeze() for z in (tex, part, pres, uni)] + [
        deborde(creux, M).cpu().numpy() if fins else None]


def deborde(tex, M, tours=24):
    """Prolonge les couleurs autour des ilots de la texture, pour eviter des coutures visibles de loin."""
    x, p = tex.permute(2, 0, 1)[None], M.float()[None, None]
    x = x * p
    for _ in range(tours):
        s, n = nnf.avg_pool2d(x, 3, 1, 1), nnf.avg_pool2d(p, 3, 1, 1)
        neuf = (p == 0) & (n > 0)
        x = torch.where(neuf, s / n.clamp(min=1e-6), x)
        p = torch.where(neuf, 1., p)
    return x[0].permute(1, 2, 0)


# ---------------------------------------------------------------- fichier final

def jpeg(image, qualite=94):
    b = io.BytesIO()
    image.convert("RGB").save(b, "JPEG", quality=qualite, subsampling=0)
    b.seek(0)
    j = Image.open(b)
    j.load()
    return j


def reflet_doux(chemin, force):
    """Reflet blanc attenue (extension glTF KHR_materials_specular) : la lumiere est deja dans la photo."""
    with open(chemin, "rb") as f:
        d = f.read()
    n = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20 + n])
    for m in j.get("materials", []):
        m.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": force}
    j["extensionsUsed"] = sorted(set(j.get("extensionsUsed", [])) | {"KHR_materials_specular"})
    t = json.dumps(j, separators=(",", ":")).encode()
    t += b" " * (-len(t) % 4)
    with open(chemin, "wb") as f:
        f.write(d[:8] + struct.pack("<I", 12 + 8 + len(t) + len(d) - 20 - n) + struct.pack("<I", len(t)) + b"JSON" + t + d[20 + n:])


def de_face(sym):
    """Petite rotation qui met le plan de symetrie bien en face (les photos sont rarement prises exactement de face)."""
    if not sym:
        return np.eye(3)
    x = sym.a.cpu().numpy().astype(float)
    y = unite(np.array([0., 1, 0]) - x[1] * x)
    return np.stack([x, y, np.cross(x, y)])


def exporte(mod, tex, part, pres, uni, creux, r, sortie, droit):
    mat = mod.matiere
    mat.baseColorTexture = jpeg(Image.fromarray((tex.clip(0, 1) * 255).round().astype(np.uint8)))
    mat.metallicFactor, mat.roughnessFactor, mat.occlusionTexture = 0., .8, None
    if mat.metallicRoughnessTexture is not None and r["metal"] > 0:
        # sur les photos, les reflets du metal sont deja dans la couleur ; ailleurs, la matiere generee les cree
        n = mat.metallicRoughnessTexture.convert("RGB").resize((2048, 2048), Image.BILINEAR)
        k, vu, uni = (cv2.resize(z, n.size, interpolation=cv2.INTER_AREA) for z in (pres, part, uni * r["uni"]))
        k, vu = 1 - (1 - k) * (1 - uni), 1 - (1 - vu) * (1 - uni)  # metal deja vu en photo : meme aspect partout, a moitie (100 % : trop mat)
        n = np.asarray(n, np.float32) / 255
        n = np.stack([np.ones_like(k), n[..., 1] * (1 - vu) + .8 * vu, n[..., 2] * (1 - k) * r["metal"]], -1)
        mat.metallicFactor = mat.roughnessFactor = 1.
        mat.metallicRoughnessTexture = Image.fromarray((n * 255).round().astype(np.uint8))
    else:
        mat.metallicRoughnessTexture = None
    if mat.normalTexture is not None:  # le relief fin se voit deja dans la photo : pas deux fois
        n = mat.normalTexture.convert("RGB")
        k = cv2.resize(part * (1 - r["relief"]), n.size)[..., None]
        n = np.asarray(n, np.float32) * (1 - k) + np.array([128, 128, 255], np.float32) * k
        if creux is not None:  # la ou les images montrent le relief, il remplace celui de la sculpture
            c = cv2.resize(creux, mat.normalTexture.size, interpolation=cv2.INTER_AREA)
            lu = c[..., :3] * [r["grain"], r["grain"], 1]
            lu = lu / (np.linalg.norm(lu, axis=-1, keepdims=True) + 1e-6) * 127 + 128
            n = n * (1 - c[..., 3:]) + lu.astype(np.float32) * c[..., 3:]
        mat.normalTexture = jpeg(Image.fromarray(n.clip(0, 255).round().astype(np.uint8)), 95)
    pos, nor = mod.pos[mod.soude], mod.nor[mod.soude]
    R = np.array(r["redresse"], float) if r["redresse"] else droit  # remet l'objet droit et de face si la photo etait prise de biais ou d'en haut
    pos, nor = pos @ R.T, nor @ R.T
    garde, faces = np.unique(mod.faces, return_inverse=True)  # sans les sommets des morceaux retires
    g = trimesh.Trimesh(np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1)[garde], faces.reshape(-1, 3), process=False,
                        vertex_normals=np.stack([nor[:, 0], nor[:, 2], -nor[:, 1]], 1)[garde],
                        visual=trimesh.visual.TextureVisuals(uv=mod.uv[garde], material=mat))
    g.export(sortie, include_normals=True)
    reflet_doux(sortie, r["reflet"])


REGLAGES = {"taille": 4096, "cameras": [], "connus": False, "passes": 5, "accord": .85, "portee": .08, "teinte": 0., "clarte": 0., "matiere": 1., "uni": .5,
            "metal": 1., "lumiere": 1., "relief": .5, "reflet": .3, "redresse": None, "profondeur": None, "rayon": .015,
            "details": 1.25, "grain": 1., "symetrie": True}


def image_texture(im, T=None):
    im = im.convert("RGB")
    return tt(np.asarray(im if T is None else im.resize((T, T), Image.LANCZOS), np.float32) / 255)


def main(chemin):
    with open(chemin, encoding="utf-8") as f:
        t = json.load(f)
    r = {**REGLAGES, **t.get("reglages", {})}
    dossier = t["raft"]
    mod = Modele(t["modele"])
    vues = [Vue(n, d) for n, d in t["vues"].items()]
    for v in vues:
        v.connu = r["connus"]
    if r["profondeur"]:  # mesuree par fidelite.py ; la vue de l'image ne change pas
        k = r["profondeur"]
        mod.pos = cameras.etire(mod.pos, t["vues"][k["vue"]], k["pente"], k["milieu"])
        mod.normales()
    base = image_texture(mod.matiere.baseColorTexture, 2048)
    dit(f"{len(mod.faces)} triangles, contours au depart :", [round(recouvrement(mod.rendu(v, base)[0], v.masque), 3) for v in vues])
    dit("morceaux detaches retires :", mod.morceaux_perdus(vues))
    mod.voisins()
    mod.tendus = np.zeros(len(mod.pos), bool)  # rempli par rebouche
    for v in vues:  # une seule image : le modele a ete fait pour sa camera, on n'y touche pas
        if v.nom in r["cameras"]:
            dit("camera", affine_camera(mod, v, base, dossier))
    couples = surface(mod).faces_proches()
    if r["connus"]:
        dit(recale(mod, vues, base, dossier))
    if r["connus"] or r.get("rebouche"):  # meme apres Direct3D-V3 : ses trous, un peu decales, se verraient en double (essaye)
        dit(rebouche(mod, vues, base))
    for k in range(3 if r["connus"] else int(r["passes"])):
        dit("surface :", aligne(mod, vues, base, (60, 20, 8, 5, 4)[min(k, 4)], (90, 70, 50, 30, 20)[min(k, 4)], dossier,
                               r["rayon"] * (3, 2, 1.5, 1, 1)[min(k, 4)]))
    if r["connus"] or r.get("paires"):
        for souplesse, maxi, rayon in ((8, 60, 1), (5, 40, .8)):
            dit("surface, photos entre elles :", aligne(mod, vues, base, souplesse, maxi, dossier, r["rayon"] * rayon, 512))
    separe(mod, couples)
    sym = cisele(mod, vues, base, r, dossier)
    if r["connus"]:  # graver le relief a un peu deplace la surface : les photos sont remises d'accord
        repasse(mod)
        dit("surface, photos entre elles :", aligne(mod, vues, base, 1, 20, dossier, r["rayon"] * .4, RES))
        repasse(mod)
        if sym:
            sym.cale(surface(mod))
    separe(mod, couples)
    fond = image_texture(Image.open(t["fond"])) if t.get("fond") else image_texture(mod.matiere.baseColorTexture)
    tex, part, pres, uni, creux = colorie(mod, vues, base, fond, r, dossier, sym)
    droit = np.eye(3) if r["connus"] else de_face(sym)
    exporte(mod, tex, part, pres, uni, creux, r, t["sortie"], droit)
    with open(t["sortie"] + ".json", "w", encoding="utf-8") as f:
        json.dump({"vues": {v.nom: v.json() for v in vues}, "contours": {v.nom: recouvrement(mod.rendu(v, base)[0], v.masque) for v in vues},
                   "part_photo": float((part > .5).mean()), "rotation": np.array(r["redresse"] or droit, float).tolist()}, f)
    dit("ok", t["sortie"], os.path.getsize(t["sortie"]) // 1024, "Ko")


if __name__ == "__main__":
    main(sys.argv[1])
