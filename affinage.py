"""
Relief refait par Direct3D-V3 1.1 (licence MIT), entre la sculpture de Pixal3D et le report des couleurs (projection.py).

Pixal3D donne la bonne forme mais des bords dechires et des trous en bouillie. Direct3D-V3 repart de ce maillage et resculpte sa surface
d'apres les images de relief que Photofacette tire deja des photos. Il ne rend que la forme : elle est simplifiee, depliee, puis recoit les couleurs
et le metal de l'ancien maillage ; projection.py remet ensuite les vraies couleurs des photos par-dessus.

Il tourne dans ComfyUI (chemins.py dit lequel : le meme que Pixal3D, ou un autre). Sans lui, Photofacette saute cette etape.
"""
import os
import time

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import chemins
import pixal3d
from langue import tr

COMFYUI, POIDS = chemins.DIRECT3D, chemins.POIDS_DIRECT3D
ETAPES = {res: f"direct3d_v3_1.1_{res}_int8_convrot.safetensors" for res in ("512", "1024")}
OEIL = "dino_v3_vit_h_bf16.safetensors"
FICHIERS = [*(("diffusion_models", f) for f in ETAPES.values()), ("clip_vision", OEIL)]
VUES = {"front": (0, -1, 0), "left": (1, 0, 0), "back": (0, 1, 0), "right": (-1, 0, 0), "top": (0, 0, 1), "bottom": (0, 0, -1)}
# ci-dessus : les seules vues que Direct3D-V3 connait, et d'ou elles regardent l'objet
DE_BIAIS = 25    # en degres : au-dela, une photo n'est plus une vue de face, de cote, de dessus...
PAS = 8          # 15 pas : deux fois plus long
LIMITE = 600     # en secondes
MAXI = 5         # la 6e vue ne tient plus dans 12 Go de memoire graphique : 46 s par pas au lieu de 21. C'est le dessous qui saute


def manque():
    """Ce qui empeche d'affiner le relief sur ce PC ; texte vide si tout est la."""
    python = os.path.join(COMFYUI, "venv", "Scripts", "python.exe")
    if not os.path.exists(os.path.join(COMFYUI, "main.py")) or not os.path.exists(python):
        return tr("Direct3D-V3 introuvable dans", "Direct3D-V3 not found in") + f" {COMFYUI}"
    absents = [f for d, f in FICHIERS if not os.path.exists(os.path.join(POIDS, d, f))]
    return tr(f"fichiers de poids absents dans {POIDS} : ", f"weight files missing from {POIDS}: ") + ", ".join(absents) if absents else ""


class Atelier(pixal3d.Atelier):
    def commande(self, port):
        return [os.path.join(COMFYUI, "venv", "Scripts", "python.exe"), os.path.join(COMFYUI, "main.py"), "--port", str(port),
                "--base-directory", os.path.join(pixal3d.ICI, "comfy_photofacette"), "--models-directory", POIDS,
                "--input-directory", self.entrees, "--output-directory", self.sorties,
                "--temp-directory", os.path.join(self.dossier, "temp"), "--user-directory", os.path.join(self.dossier, "user"),
                "--database-url", "sqlite:///:memory:", "--disable-auto-launch", "--offline", "--cache-none", "--disable-pinned-memory"]


def droites(cams):
    """Les vues prises assez en face d'un cote de l'objet pour servir de guide."""
    return [v for v, axe in VUES.items() if v in cams and np.array(cams[v]["c2w"])[:3, 2] @ axe > np.cos(np.radians(DE_BIAIS))][:MAXI]


def quarts(v, cam):
    """Quarts de tour a donner a l'image du dessus ou du dessous : Direct3D-V3 veut l'arriere de l'objet en haut."""
    if v not in ("top", "bottom"):
        return 0
    droite, haut = np.array(cam["c2w"])[1, :2]
    return int(np.argmax([haut, droite, -haut, -droite]))


def tourne(relief, k):
    """Tourne une image de relief de k quarts de tour ; les orientations qu'elle contient tournent avec elle."""
    r = np.rot90(relief, k)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    x, y = [(x, y), (255 - y, x), (255 - x, 255 - y), (y, 255 - x)][k]
    return np.stack([x, y, z], -1)


def graphe(vues, entree, sortie, faces):
    n = pixal3d.n
    g = {"oeil": n("CLIPVisionLoader", clip_name=OEIL), "avant": n("LisMaillage", chemin=entree)}
    for v in vues:
        g["i_" + v] = n("LoadImage", image=v + ".png")
        g["m_" + v] = n("LoadImageMask", image=v + "_m.png", channel="red")
    guide = "guide"
    g[guide] = n("Direct3DV3Conditioning", clip_vision=["oeil", 0], resolution="512", mesh=["avant", 0],
                 **{f"{v}_image": ["i_" + v, 0] for v in vues}, **{f"{v}_mask": ["m_" + v, 0] for v in vues})
    for res, poids in ETAPES.items():
        if res != "512":
            g["guide" + res] = n("Direct3DV3UpsampleStage", positive=[guide, 0], samples=["tirage", 0], resolution=res)
            guide = "guide" + res
        g["poids" + res] = n("UNETLoader", unet_name=poids, weight_dtype="default")
        g["force" + res] = n("CFGOverride", model=["poids" + res, 0], cfg=4., start_percent=.1, end_percent=.9)
        tirage = "tirage" if res == "512" else "tirage" + res
        g[tirage] = n("KSampler", model=["force" + res, 0], seed=2026, steps=PAS, cfg=1., sampler_name="lcm", scheduler="simple",
                      positive=[guide, 0], negative=[guide, 1], latent_image=[guide, 2], denoise=1.)
    g["forme"] = n("Direct3DV3Decode", samples=[tirage, 0])
    g["soude"] = n("WeldVertices", mesh=["forme", 0], epsilon_rel=1e-5, epsilon_abs=0.)
    # la surface est refaite d'un seul bloc : Direct3D-V3 la dedouble par endroits, ce qui laissait des dechirures et de petits trous
    g["bloc"] = n("RemeshMesh", mesh=["soude", 0], resolution=1024, sign_mode="solid", sign_mode__fill=20., sign_mode__qef=True, band=1.,
                  project_back=0., fix_poles=False, smooth_iters=0, drop_small_components=.001, precluster_max_verts=20_000_000)
    g["simple"] = n("DecimateMesh", mesh=["bloc", 0], target_face_count=int(faces), placement_mode="midpoint")
    g["deplie"] = n("UnwrapMesh", mesh=["simple", 0], segmenter="pec", resolution=4096, padding=3, weld_distance=0.)
    g["ecrit"] = n("EcrisMaillage", maillage=["deplie", 0], chemin=sortie)
    return g


def _vectoriel(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _releve(ancien, combien=3_000_000):
    """Points tires sur l'ancien maillage : position, orientation, et ce que ses textures y montrent."""
    m = trimesh.load(ancien, force="mesh", process=False)
    v, f, uv, matiere = np.asarray(m.vertices), np.asarray(m.faces), np.asarray(m.visual.uv), m.visual.material
    hasard = np.random.default_rng(0)
    k = hasard.choice(len(f), combien, p=m.area_faces / m.area)
    r = hasard.random((combien, 2))
    r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
    poids = np.c_[1 - r.sum(1), r][..., None]
    points, uv = (v[f[k]] * poids).sum(1), (uv[f[k]] * poids).sum(1) % 1
    lu = {}
    for nom in ("baseColorTexture", "metallicRoughnessTexture"):
        if getattr(matiere, nom, None) is not None:
            im = np.asarray(getattr(matiere, nom).convert("RGB"))
            h, l = im.shape[:2]
            lu[nom] = im[((1 - uv[:, 1]) * h).astype(int).clip(0, h - 1), (uv[:, 0] * l).astype(int).clip(0, l - 1)]
    return points, m.face_normals[k], lu, matiere


def _carte(p, f, uv, taille):
    """Pour chaque pixel de la nouvelle texture : est-il utilise, et quel point de la surface, tourne vers ou, montre-t-il ?"""
    t = np.c_[uv[:, 0], 1 - uv[:, 1]][f] * taille
    x0, x1 = np.floor(t.min(1)).astype(int).clip(0, taille - 1), np.ceil(t.max(1)).astype(int).clip(0, taille - 1)
    cote = x1 - x0 + 1
    combien = cote.prod(1)
    points, sens, pris = np.zeros((taille ** 2, 3), np.float32), np.zeros((taille ** 2, 3), np.float32), np.zeros(taille ** 2, bool)
    nor = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-20)
    for lot in np.array_split(np.arange(len(f)), int(combien.sum() // 2e7) + 1):  # par lots : la memoire reste sage
        i = np.repeat(lot, combien[lot])
        rang = np.arange(len(i)) - np.repeat(np.cumsum(combien[lot]) - combien[lot], combien[lot])
        x, y = x0[i, 0] + rang % cote[i, 0], x0[i, 1] + rang // cote[i, 0]
        a, b, c, d = t[i, 0], t[i, 1], t[i, 2], np.c_[x + .5, y + .5]
        aire = _vectoriel(b - a, c - a)
        aire = np.where(np.abs(aire) < 1e-12, 1e-12, aire)
        u, w = _vectoriel(d - a, c - a) / aire, _vectoriel(b - a, d - a) / aire
        k = (u > -.02) & (w > -.02) & (u + w < 1.02)
        i, x, y, u, w = i[k], x[k], y[k], u[k, None], w[k, None]
        ou = y * taille + x
        points[ou], sens[ou], pris[ou] = p[f[i, 0]] * (1 - u - w) + p[f[i, 1]] * u + p[f[i, 2]] * w, nor[i], True
    return points, sens, pris


def habille(p, f, uv, ancien, sortie, taille=2048, texture=4096):
    """Ecrit le maillage avec les couleurs et le metal de l'ancien, pris au point le plus proche tourne du meme cote."""
    vieux, vieux_sens, lu, matiere = _releve(ancien)
    points, sens, pris = _carte(p, f, uv, taille)
    ou = np.flatnonzero(pris)
    d, k = cKDTree(np.c_[vieux, .02 * vieux_sens].astype(np.float32)).query(np.c_[points[ou], .02 * sens[ou]], k=4, workers=8)
    poids = 1 / (d + 1e-4)
    poids = (poids / poids.sum(1, keepdims=True))[..., None]
    bord = tuple(distance_transform_edt(~pris.reshape(taille, taille), return_distances=False, return_indices=True))
    images = {}
    for nom, c in lu.items():
        im = np.zeros((taille ** 2, 3), np.float32)
        im[ou] = (c[k] * poids).sum(1)
        im = im.reshape(taille, taille, 3)[bord].clip(0, 255).astype(np.uint8)
        images[nom] = Image.fromarray(im).resize((texture, texture), Image.BICUBIC)
    m = trimesh.Trimesh(p, f, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        metallicFactor=matiere.metallicFactor, roughnessFactor=matiere.roughnessFactor, **images))
    m.vertex_normals  # calculees ici pour etre ecrites dans le fichier
    m.export(sortie)


def affine(brut, cadres, cams, reliefs, sortie, dossier, faces=400000, texture=4096, bat=None):
    """brut : GLB de Pixal3D. cadres, cams, reliefs : {vue: ...}, comme dans fidelite.py. Ecrit `sortie` (GLB) et renvoie les vues utilisees."""
    vues, debut = droites(cams), time.time()
    if not vues:
        raise RuntimeError(tr("aucune photo prise de face, de cote, de dessus ou de dessous", "no photo taken from the front, side, top or bottom"))
    m = trimesh.load(brut, force="mesh", process=False)
    with Atelier(dossier) as a:
        avant, apres = os.path.join(dossier, "avant.npz"), os.path.join(dossier, "apres.npz")
        np.savez(avant, points=np.asarray(m.vertices, np.float32), faces=np.asarray(m.faces, np.int32))
        for v in vues:
            k = quarts(v, cams[v])
            relief = np.asarray(Image.open(reliefs[v]).convert("RGB").resize((1536, 1536), Image.LANCZOS))
            Image.fromarray(tourne(relief, k)).save(os.path.join(a.entrees, f"{v}.png"))
            masque = np.rot90(cadres[v].masque(1536), k).astype(np.uint8) * 255
            Image.fromarray(masque).convert("RGB").save(os.path.join(a.entrees, f"{v}_m.png"))
        a.calcule(graphe(vues, avant, apres, faces), limite=LIMITE, bat=bat)
    with np.load(apres) as z:
        p, f, uv = z["points"].astype(np.float64), z["faces"].astype(np.int64), z["uv"].astype(np.float64)
    if len(f) < 1000 or not np.isfinite(p).all():
        raise RuntimeError(tr("maillage vide", "empty mesh"))
    habille(p, f, uv, brut, sortie, texture=texture)
    return {"vues": vues, "triangles": len(f), "secondes": round(time.time() - debut)}
