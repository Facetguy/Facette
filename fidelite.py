"""
Mode "Fidelite maximale" : le modele 3D est sculpte puis colore pour coller aux images de depart.

  1. des ebauches de Pixal3D servent de repere : objet droit, de face (voir repere) ;
  2. position et perspective de l'appareil photo mesurees pour chaque image (cameras.py, MoGe) ;
  3. plusieurs ebauches de Pixal3D ; un juge garde la meilleure (voir choisis) ;
  4. cette ebauche est finie en haute definition (pixal3d.py), et sa profondeur corrigee si elle est exageree ;
  5. les vraies couleurs des images sont reportees dessus (projection.py).

L'appli doit avoir vide la carte graphique avant l'appel : Pixal3D a besoin des 12 Go.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

import affinage
import cameras
import pixal3d
import chemins
import rasteriseur
import relief
from agrandisseur import Agrandisseur
from langue import tr

ICI = os.path.dirname(os.path.abspath(__file__))
MODELES = chemins.MODELES
DERNIERE = os.path.join(chemins.DONNEES, "derniere-generation")
ESSAIS = {1: 6, 2: 4, 3: 4, 4: 4}  # ebauches comparees, selon le nombre d'images
MARGE = 1.1      # l'objet occupe 1 / MARGE du cadre, comme a l'entrainement de Pixal3D
BORD = .485      # Pixal3D travaille dans un cube de -0,5 a 0,5 : ce qui depasse est coupe net (pointe d'epee, haut d'un chapeau)
SCULPTE = 4      # images montrees a Pixal3D : chacune prend 4 Go de memoire. Les autres servent au calage, au relief et aux couleurs
RECONNUE = .75   # une image en plus dont le contour ne colle pas a l'objet est ignoree
JUMELLE = .8     # part symetrique a partir de laquelle la photo d'un cote, retournee, sert aussi de photo de l'autre
ETIRE = 1.15     # une seule image : apres un recul, un objet plus long que ca est suspect...
ACCORD_MIN = .8  # ... et etire si la profondeur lue sur la photo ne suit pas (elephant .65, poisson vraiment long .92)
ECART_MAX = .04  # au-dela, les deux IA ont imagine des poses differentes (chien assis / debout : .05 ; sinon .006 a .032)


# ---------------------------------------------------------------- cadrages

class Cadre:
    """Carre decoupe dans une image autour de l'objet, et la camera qui va avec."""

    def __init__(self, image, cx=None, cy=None, demi=None):
        self.image = image.convert("RGBA")
        y, x = np.where(np.asarray(self.image)[..., 3] > 128)
        if not len(x):
            raise ValueError(tr("objet introuvable dans l'image apres suppression de l'arriere-plan", "no object left in the picture once the background is removed"))
        x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
        self.cx = (x0 + x1) / 2 if cx is None else cx
        self.cy = (y0 + y1) / 2 if cy is None else cy
        self.demi = demi or max(self.cx - x0, x1 - self.cx, self.cy - y0, y1 - self.cy) * MARGE

    @property
    def boite(self):
        return self.cx - self.demi, self.cy - self.demi, self.cx + self.demi, self.cy + self.demi

    def coupe(self, image, taille, filtre=Image.BICUBIC, fond=0):
        boite, k = self.boite, 2 * self.demi / taille
        if k > 1.5 and filtre != Image.NEAREST:  # grande photo : la reduire d'abord proprement, sinon les details scintillent
            l, h = (max(1, round(c / k)) for c in image.size)
            boite = tuple(b * n / c for b, n, c in zip(boite, (l, h) * 2, image.size * 2))
            image = image.resize((l, h), Image.LANCZOS)
        return image.transform((taille, taille), Image.Transform.EXTENT, boite, filtre, fillcolor=fond)

    def noir(self, taille=1024):
        """Objet sur fond noir, l'entree attendue par Pixal3D."""
        a = np.asarray(self.image).astype(np.float32)
        a[..., :3] *= a[..., 3:] / 255
        a = Image.fromarray(a.round().astype(np.uint8), "RGBA")
        return self.coupe(a, taille, fond=(0, 0, 0, 0)).convert("RGB")

    def masque(self, taille):
        return np.asarray(self.coupe(self.image.getchannel("A"), taille, Image.BILINEAR)) > 128

    def champ(self, focale):
        return 2 * math.degrees(math.atan(self.demi / focale))


def haute_definition(cadre, agrandisseur, taille=2048):
    """Le cadre en grand, avec transparence. Une petite image est agrandie par IA, mais garde ses couleurs."""
    rvb, alpha = cadre.image.convert("RGB"), cadre.image.getchannel("A")
    grand = cadre.coupe(rvb, taille)
    if cadre.demi * 2 < taille * .8:
        cote = min(taille, int(math.ceil(cadre.demi * 2)))
        net = np.asarray(agrandis(cadre.coupe(rvb, cote), agrandisseur).resize((taille, taille), Image.LANCZOS), np.float32)
        s = 3 * taille / cote
        net = net - cv2.GaussianBlur(net, (0, 0), s) + cv2.GaussianBlur(np.asarray(grand, np.float32), (0, 0), s)
        grand = Image.fromarray(net.clip(0, 255).round().astype(np.uint8))
    grand.putalpha(cadre.coupe(alpha, taille, Image.BILINEAR))
    return grand


def agrandis(image, agrandisseur, pave=512, bord=16):
    """Agrandissement x4 par paves : la memoire graphique ne depend pas de la taille de l'image."""
    l, h = image.size
    if max(l, h) <= pave:
        return agrandisseur(image)
    sortie = Image.new("RGB", (l * 4, h * 4))
    for y in range(0, h, pave):
        for x in range(0, l, pave):
            x0, y0, x1, y1 = max(x - bord, 0), max(y - bord, 0), min(x + pave + bord, l), min(y + pave + bord, h)
            m = agrandisseur(image.crop((x0, y0, x1, y1)))
            sortie.paste(m.crop(((x - x0) * 4, (y - y0) * 4, (min(x + pave, l) - x0) * 4, (min(y + pave, h) - y0) * 4)), (x * 4, y * 4))
    return sortie


# ---------------------------------------------------------------- juge des ebauches

def lis_glb(chemin):
    m = trimesh.load(chemin, process=False, force="mesh")
    return cameras.vers_pixal(m.vertices), np.asarray(m.faces).astype(np.int64)


def silhouette(V, F, cam, res=512):
    """Contour, normales (dans le repere de l'appareil) et profondeur du maillage vu par une camera."""
    c = np.array(cam["c2w"])
    q = (V - c[:3, 3]) @ c[:3, :3]
    d, f = -q[:, 2], res / 2 / math.tan(math.radians(cam["fov"]) / 2)
    pres, loin = max(d.min(), .05) * .9, d.max() * 1.1
    z = (loin + pres) / (loin - pres) - 2 * loin * pres / ((loin - pres) * d)
    x, y = f * q[:, 0] / d + res / 2, -f * q[:, 1] / d + res / 2
    p = np.stack([(2 * (x - .5) / (res - 1) - 1) * d, (2 * (y - .5) / (res - 1) - 1) * d, z * d, d], 1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fi, ba = (r.cpu().numpy() for r in rasteriseur.rasterize(torch.tensor(p, dtype=torch.float32, device=dev)[None], torch.tensor(F, device=dev), (res, res)))
    nor = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nor = nor / (np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12) @ c[:3, :3]
    image = np.zeros((res, res, 3))
    image[fi > 0] = nor[fi[fi > 0] - 1]
    image *= np.where(image[..., 2:] < 0, -1, 1)  # une surface visible regarde l'appareil, quel que soit le sens de ses triangles
    prof = np.zeros((res, res))
    prof[fi > 0] = (d[F[fi[fi > 0] - 1]] * ba[fi > 0]).sum(-1)
    return fi > 0, image, prof


def juge(chemin, cams, masques, normales):
    """Fidelite d'une ebauche aux images : (contour commun, accord du relief), moyennes sur les vues."""
    V, F = lis_glb(chemin)
    notes = []
    for v in masques:
        m, nor, _ = silhouette(V, F, cams[v])
        deux = m & masques[v]
        relief = np.clip((nor[deux] * normales[v][deux]).sum(-1), -1, 1).mean() if deux.any() else 0
        notes.append((deux.sum() / max((m | masques[v]).sum(), 1), relief))
    return tuple(np.mean(notes, 0))


def lis_normales(cadre, chemin, res=512):
    """Normales estimees par MoGe sur l'image entiere, dans le cadre de l'objet."""
    entiere = Image.open(chemin).convert("RGB").resize(cadre.image.size, Image.BILINEAR)
    a = np.asarray(cadre.coupe(entiere, res, Image.BILINEAR, (128, 128, 255)), np.float32) / 127.5 - 1
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-6)


def lis_profondeur(cadre, chemin, res=512):
    p = Image.fromarray(np.nan_to_num(np.load(chemin), posinf=0, neginf=0).astype(np.float32))
    return np.asarray(cadre.coupe(p.resize(cadre.image.size, Image.NEAREST), res, Image.NEAREST))


# ---------------------------------------------------------------- chaine complete

def cale(points, images, focales, attendu=None, large=None):
    """Camera et cadrage de chaque vue, mesures sur une forme de reference. L'objet est ramene au centre du cube unite."""
    lo, hi = points.min(0), points.max(0)
    mesures, _ = cameras.mesure((points - (lo + hi) / 2) / (hi - lo).max(), images, focales, attendu, large=large)
    cams, cadres = {}, {}
    for v, m in mesures.items():
        c = cadres[v] = Cadre(images[v], m["cx"], m["cy"])
        cams[v] = pixal3d.camera(m["azimut"], m["elevation"], m["distance"] / MARGE, c.champ(m["px_par_unite"] * m["distance"]))
    return mesures, cams, cadres


def depasse(chemins):
    """Boite (bas, haut) a donner a l'objet si la plupart de ces ebauches sont coupees par un bord du cube, sinon None."""
    V = [lis_glb(f)[0] for f in chemins]
    lo, hi = np.array([v.min(0) for v in V]), np.array([v.max(0) for v in V])
    bas, haut = (lo < -BORD).mean(0) >= .5, (hi > BORD).mean(0) >= .5
    return (np.median(lo, 0) - .1 * bas, np.median(hi, 0) + .1 * haut) if (bas | haut).any() else None


def profondeur_ebauches(chemins, cam, cadre, profondeur):
    """Une seule image. (longueur des ebauches comparee a leur taille vue de face, accord de leur profondeur avec celle que MoGe
    lit sur la photo : 1 = d'accord, moins = ebauches trop etirees). Medianes sur les ebauches."""
    photo, masque, r = lis_profondeur(cadre, profondeur), cadre.masque(512), []
    for f in chemins:
        V, F = lis_glb(f)
        P = cameras.points_surface(V, F, 15000)
        t = np.quantile(P, .985, axis=0) - np.quantile(P, .015, axis=0)
        m, _, z = silhouette(V, F, cam)
        k = m & masque & (photo > 0)
        r.append((t[1] / max(t[0], t[2]), cameras.pente_profondeur(P, z[k], photo[k], P, np.eye(3))[2] if k.sum() > 500 else 1.))
    return tuple(float(x) for x in np.median(r, 0))


def recadre(images, cams, cadres, boite):
    """Memes appareils photo, mais le cube de Pixal3D est deplace et agrandi pour contenir toute la boite."""
    lo, hi = boite
    cams2, cadres2 = {}, {}
    for v, c in cadres.items():
        m, focale = np.array(cams[v]["c2w"]), c.demi / math.tan(math.radians(cams[v]["fov"]) / 2)
        seule = len(cadres) == 1
        centre = (lo + hi) / 2 * ([1, 0, 1] if seule else 1)  # une seule image : la distance de l'objet n'est pas reglable
        k = 1 / MARGE / (2 * np.maximum(hi - centre, centre - lo).max())
        q = (centre - m[:3, 3]) @ m[:3, :3]
        cx, cy = c.cx - focale * q[0] / q[2], c.cy + focale * q[1] / q[2]
        if seule:
            cadres2[v] = Cadre(images[v], cx, cy, c.demi / k)
            cams2[v] = pixal3d.de_face(cadres2[v].champ(focale))
        else:
            p = (m[:3, 3] - centre) * k
            arriere = p / np.linalg.norm(p)
            haut = np.cross(arriere, m[:3, 0])  # la camera pivote le moins possible
            haut /= np.linalg.norm(haut)
            m[:3, :3], m[:3, 3] = np.stack([np.cross(haut, arriere), haut, arriere], 1), p
            cadres2[v] = Cadre(images[v], cx, cy)
            cams2[v] = {"c2w": m.tolist(), "fov": cadres2[v].champ(focale)}
    return cams2, cadres2


def connue(images, appareils, boite):
    """Appareils photo connus (photos prises par liens.py) : le cube de Pixal3D est pose sur la boite de l'objet, rien n'est devine."""
    lo, hi = boite
    centre, k = (lo + hi) / 2, 1 / MARGE / (hi - lo).max()
    cams, cadres = {}, {}
    for v, im in images.items():
        c = cadres[v] = Cadre(im, im.width / 2, im.height / 2)
        m = np.array(appareils[v]["c2w"], float)
        m[:3, 3] = (m[:3, 3] - centre) * k
        cams[v] = {"c2w": m.tolist(), "fov": c.champ(im.width / 2 / math.tan(math.radians(appareils[v]["fov"]) / 2))}
    return cams, cadres


def boite_connue(images, appareils):
    """Boite de l'objet d'apres des appareils connus ; None s'il en manque, s'ils regardent tous dans le meme sens ou se contredisent."""
    if not appareils or not set(images) <= set(appareils):
        return None
    dirs = np.array([np.array(appareils[v]["c2w"])[:3, 2] for v in images])
    if np.abs(dirs @ dirs.T).min() > .6:  # la profondeur de l'objet ne serait vue par personne
        return None
    boite, accords = cameras.enveloppe({v: im.getchannel("A") for v, im in images.items()}, {v: appareils[v] for v in images})
    return boite if min(accords.values()) > .85 else None


def contour(mesures):
    return np.mean([m["contour"] for m in mesures.values()])


class CotesInverses(Exception):
    """Gauche et droite echangees : la forme de reference a ete faite a l'envers, il faut la refaire."""


def echange(d):
    """Les memes vues, gauche et droite echangees."""
    autre = lambda v: v.replace("left", "?").replace("right", "left").replace("?", "right")
    return {autre(v): x for v, x in dict(d).items()}


def supposes(images, focales, hauteur):
    """Appareils et cadrages supposes, sans rien mesurer : l'appareil a tourne autour de l'objet, `hauteur` degres au-dessus de lui.
    L'objet a la meme hauteur sur toutes les photos : elle donne l'echelle de chacune."""
    cams, cadres, tailles = {}, {v: Cadre(im) for v, im in images.items()}, {}
    for v, c in cadres.items():
        y, x = np.where(np.asarray(c.image)[..., 3] > 128)
        tailles[v] = np.ptp(x) + 1, np.ptp(y) + 1
    large = max(1., *(l / h for l, h in tailles.values()))
    for v, c in cadres.items():
        cams[v] = pixal3d.camera(cameras.NOMINAL[v][0][0], hauteur, focales[v] / (tailles[v][1] * MARGE * large), c.champ(focales[v]))
    return cams, cadres


def repere(atelier, images, focales, normales, graine, infos, suivi=lambda part, texte: None):
    """Plusieurs photos : place les appareils sans forme de reference. Deux sortes de departs, car chacune echoue sur certains objets :
    des ebauches faites de la photo de face seule, posees a plat ; et des ebauches de toutes les photos, avec des appareils supposes.
    Chaque depart est note (contour et relief, sur toutes les photos), les meilleurs sont refaits avec les appareils mesures.
    Renvoie (gauche et droite echangees ?, mesures, cams, cadres)."""
    fait, total = [0], 12 if any("left" in v or "right" in v for v in images) else 9  # l'etape la plus longue avant la sculpture : montrer qu'elle avance
    suivi(.05, tr("Placement des photos autour de l'objet (2 a 5 min)", "Placing the photos around the object (2 to 5 min)"))

    def essaie(V, F, inverse, attendu, large):
        fait[0] = min(fait[0] + 1, total)
        suivi(.05 + .09 * fait[0] / total, tr(f"Placement des photos autour de l'objet : essai {fait[0]} sur {total} (2 a 5 min en tout)",
                                              f"Placing the photos around the object: try {fait[0]} of {total} (2 to 5 min in all)"))
        im, fo, no = (echange(d) if inverse else d for d in (images, focales, normales))
        P = cameras.points_surface(V, F, 40000)
        lo, hi = P.min(0), P.max(0)
        mesures, cams, cadres = cale(P, im, fo, attendu, large)
        W = (V - (lo + hi) / 2) / (hi - lo).max() / MARGE
        notes = []
        for v in im:
            m, relief, _ = silhouette(W, F, cams[v])
            photo, vrai = cadres[v].masque(512), lis_normales(cadres[v], no[v])
            deux = m & photo
            notes.append((deux.sum() / max((m | photo).sum(), 1), np.clip((relief[deux] * vrai[deux]).sum(-1), -1, 1).mean() if deux.any() else 0))
        return {"note": float(np.mean(notes, 0).sum()), "inverse": inverse, "mesures": mesures, "cams": cams, "cadres": cadres}

    autour = lambda h: {v: (cameras.NOMINAL[v][0][0], h) for v in {**images, **echange(images)}}  # une photo de gauche seule devient "droite"
    face = {"front": Cadre(images["front"])}
    ebauches(atelier, face, {"front": pixal3d.de_face(face["front"].champ(focales["front"]))}, normales, [graine, graine + 1, graine + 2], "face")
    departs = []
    for s in range(graine, graine + 3):
        V, F = lis_glb(atelier.fichier(f"face_{s}"))
        bascule = cameras.debout(cameras.points_surface(V, F, 40000))[0] or -10.  # sans appui net : hauteur habituelle d'une photo a la main
        departs.append((V @ cameras.rotation(0, bascule).T, F, -bascule, f"face {s - graine + 1}"))

    def tous(inverse, hauteur):
        im, fo, no = (echange(d) if inverse else d for d in (images, focales, normales))
        cams, cadres = supposes(im, fo, hauteur)
        nom = f"tous_{int(inverse)}_{hauteur}"
        ebauches(atelier, cadres, cams, no, [graine], nom)
        return *lis_glb(atelier.fichier(f"{nom}_{graine}")), hauteur, f"toutes, {hauteur} deg"

    departs += [tous(False, h) for h in (5, 20)]
    essais = [{**essaie(V, F, False, autour(h), 1.), "nom": nom, "depart": (V, F, h)} for V, F, h, nom in departs]
    if any("left" in v or "right" in v for v in images):  # "gauche" : celle de l'objet ou la mienne ? on compare les deux sens
        V, F, h = max(essais[:3], key=lambda e: e["note"])["depart"]
        essais.append({**essaie(V, F, True, autour(h), 1.), "nom": "face, echange"})
        for hauteur in (5, 20):
            V, F, h, nom = tous(True, hauteur)
            essais.append({**essaie(V, F, True, autour(h), 1.), "nom": nom + ", echange"})
    infos["repere"] = {e["nom"]: round(e["note"], 3) for e in essais}

    def refait(e, nom):
        im, no = (echange(d) if e["inverse"] else d for d in (images, normales))
        ebauches(atelier, e["cadres"], e["cams"], no, [graine], nom)
        r = essaie(*lis_glb(atelier.fichier(f"{nom}_{graine}")), e["inverse"], {v: (m["azimut"], m["elevation"]) for v, m in e["mesures"].items()}, None)
        r["nom"] = e["nom"]
        return r

    essais.sort(key=lambda e: -e["note"])
    finalistes = [refait(e, f"suite_{k}") for k, e in enumerate(essais[:3])]
    if len({e["inverse"] for e in finalistes}) == 1 and any(e["inverse"] != finalistes[0]["inverse"] for e in essais):  # l'autre sens a sa chance
        finalistes.append(refait(next(e for e in essais if e["inverse"] != finalistes[0]["inverse"]), "suite_3"))
    infos["repere"]["finale"] = {("echange : " if e["inverse"] else "") + e["nom"]: round(e["note"], 3) for e in finalistes}
    mieux = max(finalistes, key=lambda e: e["note"] - .02 * e["inverse"])  # a egalite, on croit l'utilisateur
    encore = refait(mieux, "suite_fin")
    if encore["note"] > mieux["note"]:
        mieux = encore
    infos["repere"]["gagnant"] = [mieux["nom"], round(mieux["note"], 3)]
    return mieux["inverse"], mieux["mesures"], mieux["cams"], mieux["cadres"]


def jumelles(ebauche, images, cadres, cams):
    """Objet symetrique dont un seul cote est photographie : la meme photo retournee montre l'autre. Ajoute ces vues (pour la
    sculpture seulement) et renvoie leurs noms."""
    noms = {v: next(iter(echange([(v, 0)]))) for v in images if "left" in v or "right" in v}
    noms = dict([(v, a) for v, a in noms.items() if a not in images][:SCULPTE - len(images)])
    if not noms:
        return [], None
    V, F = lis_glb(ebauche)
    (a, d), part = relief.cherche_plan(relief.Surface(V, F, "cuda"))
    if part < JUMELLE:
        return [], part
    for v, autre in noms.items():
        m = np.array(cams[v]["c2w"], float)
        m[:3, 3] -= 2 * (m[:3, 3] @ a - d) * a
        m[:3, :3] -= 2 * np.outer(a, a @ m[:3, :3])
        m[:3, 0] *= -1  # image retournee
        images[autre] = images[v].transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        cadres[autre] = Cadre(images[autre], images[v].width - cadres[v].cx, cadres[v].cy, cadres[v].demi)
        cams[autre] = {"c2w": m.tolist(), "fov": cams[v]["fov"]}
    return list(noms.values()), part


def ebauches(atelier, cadres, cams, normales, graines, prefixe="ebauche"):
    """Calcule une ebauche par graine et la note. Renvoie {graine: (contour, relief)}."""
    entrees = {v: f"vue_{v}.png" for v in cadres}
    for v, c in cadres.items():
        c.noir().save(os.path.join(atelier.entrees, entrees[v]))
    atelier.calcule(pixal3d.g_ebauches(entrees, cams, graines, prefixe=prefixe))
    vraies = {v: c for v, c in cadres.items() if v in normales}  # les vues retournees (jumelles) ne jugent pas
    masques = {v: c.masque(512) for v, c in vraies.items()}
    reliefs = {v: lis_normales(c, normales[v]) for v, c in vraies.items()}
    return {s: juge(atelier.fichier(f"{prefixe}_{s}"), cams, masques, reliefs) for s in graines}


def choisis(notes, formes, ref):
    """La meilleure ebauche. Plusieurs images : celle qui leur ressemble le plus. Une seule image : de face, le recalage sur la
    photo corrigera de toute facon ; le risque est dans le dos (objet etire, morceau invente). On garde celle que la forme de
    Hunyuan confirme : deux IA independantes d'accord ont plus de chances d'avoir raison. Mesure sur 9 images nouvelles, face
    aux vues cachees : +0.04 de contour par rapport au hasard, contre +0.01 en jugeant la ressemblance de face."""
    face = {s: sum(n) for s, n in notes.items()}
    if formes is None:
        return max(face, key=face.get), None
    points = {s: cameras.points_surface(*lis_glb(f), 15000) for s, f in formes.items()}
    if ref is None:  # sans Hunyuan : l'ebauche la plus proche de toutes les autres, celle qui n'a rien d'etire ni d'invente
        ecarts = {s: np.mean([cameras.desaccord(P, Q, np.eye(3)) for k, Q in points.items() if k != s] or [(0., 0.)], 0) for s, P in points.items()}
        return min(ecarts, key=lambda s: 50 * ecarts[s][0] + ecarts[s][1]), ecarts
    for P in points.values():  # toutes les ebauches sont dans le meme repere : une seule pose suffit
        ecart, R = cameras.superpose(P, ref)
        if ecart < ECART_MAX:
            break
    else:
        return max(face, key=face.get), None
    ecarts = {s: cameras.desaccord(P, ref, R) for s, P in points.items()}
    return min(ecarts, key=lambda s: 50 * ecarts[s][0] + ecarts[s][1]), ecarts  # 50 : les deux mesures pesent autant


def finition(brut, cadres, cams, cadres_plus, cams_plus, reliefs, ref, profondeur_photo, sortie, texture, travail, infos, reglages=None,
             connus=False):
    """Du modele sorti de Pixal3D au fichier final : profondeur, pose droite, puis couleurs des images (projection.py).
    cadres_plus, cams_plus : vues que Pixal3D n'a pas recues."""
    grand = Agrandisseur(os.path.join(MODELES, "realesrgan"))
    vues = {}
    for v, c in {**cadres, **cadres_plus}.items():
        f = os.path.join(travail, f"hd_{v}.png")
        haute_definition(c, grand).save(f)
        vues[v] = {"image": f, "relief": reliefs[v], **{**cams, **cams_plus}[v]}
    del grand
    torch.cuda.empty_cache()
    redresse, profondeur = None, None  # plusieurs images : projection.py s'en charge, d'apres la symetrie
    if len(cadres) == 1:
        V, F = lis_glb(brut)
        P, cam, cadre = cameras.points_surface(V, F, 40000), cams["front"], cadres["front"]
        ecart, R = (1., None) if ref is None else cameras.superpose(P, ref)
        if ecart < ECART_MAX:
            m, _, z = silhouette(V, F, cam)
            k = m & cadre.masque(512) & (profondeur_photo > 0)
            pente = 1.
            if k.sum() > 500 and not cadres_plus:  # sinon MoGe n'a presque rien mesure : on laisse la profondeur de Pixal3D
                pente, milieu, moge, hunyuan = cameras.pente_profondeur(P, z[k], profondeur_photo[k], ref, R)
                infos["profondeur"] = f"x {pente:.2f} (MoGe {moge:.2f}, Hunyuan {hunyuan:.2f})"
            if abs(pente - 1) > .02:
                profondeur = {"vue": "front", "pente": pente, "milieu": milieu}
                P = cameras.etire(P, cam, pente, milieu)
                ecart, R = cameras.superpose(P, ref)
            # Pixal3D garde l'inclinaison de la photo : on remet l'objet droit, comme la reference
            redresse, indices = cameras.redresse(P, R)
            infos["pose"] = f"ecart {ecart:.4f}, {indices}"
        else:  # la photo fait foi : le modele reste tourne comme elle, juste mis d'aplomb
            bascule = cameras.debout(P)[0]  # photo prise d'un peu haut : l'objet penche vers l'appareil
            redresse, indices = cameras.redresse(P, cameras.rotation(0, bascule), lacet=40)
            infos["pose"] = f"bascule {bascule:.1f} deg, " + indices
    tache = os.path.join(travail, "tache.json")
    with open(tache, "w", encoding="utf-8") as f:
        json.dump({"modele": brut, "vues": vues, "sortie": sortie, "raft": os.path.join(MODELES, "raft"),
                   "reglages": {"taille": texture, "cameras": [v for v in vues if not connus and (len(cadres) > 1 or v not in cadres)],
                                 "connus": connus,
                                 "redresse": None if redresse is None else redresse.tolist(), "profondeur": profondeur, **(reglages or {})}}, f)
    p = subprocess.run([sys.executable, os.path.join(ICI, "projection.py"), tache], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=subprocess.CREATE_NO_WINDOW)
    infos["projection"] = p.stdout
    if p.returncode or not os.path.exists(sortie):
        raise RuntimeError(tr("report des couleurs en echec : ", "could not apply the colours: ") + (p.stderr or p.stdout).strip()[-600:])
    with open(sortie + ".json", encoding="utf-8") as f:
        infos.update(json.load(f))
    os.remove(sortie + ".json")
    try:
        garde_photos(vues, infos)
    except Exception:  # simple confort : le modele est deja fait
        traceback.print_exc()


def garde_photos(vues, infos):
    """Garde les photos de cette generation et les appareils, places autour du modele fini : pour trier ensuite les vrais details des
    defauts (tri.py de GLB Cleaner). Une seule generation est gardee."""
    if os.path.isdir(DERNIERE):
        shutil.rmtree(DERNIERE)
    os.makedirs(DERNIERE)
    R, gardees = np.eye(4), {}
    R[:3, :3] = infos.pop("rotation")
    for v, x in vues.items():
        c = {**x, **infos["vues"].get(v, {})}  # projection.py a pu retoucher l'appareil
        f = os.path.join(DERNIERE, f"{v}.png")
        shutil.copyfile(x["image"], f)
        gardees[v] = {"image": f, "c2w": (R @ np.array(c["c2w"], float)).tolist(), "fov": float(c["fov"])}
    with open(os.path.join(DERNIERE, "tache.json"), "w", encoding="utf-8") as f:
        json.dump({"vues": gardees}, f)


def pregrave(brut, finit, travail):
    """Premiere passe de finition, avant Direct3D-V3. En cas de panne, le modele de depart est garde."""
    fin = os.path.join(travail, "grave.glb")
    try:
        finit(fin)
        return fin
    except Exception:
        traceback.print_exc()
        return brut


def affine(brut, cadres, cams, reliefs, travail, faces, texture, infos, suivi):
    """Relief refait par Direct3D-V3 (affinage.py). Garde le modele d'avant en cas de panne, ou si le contour s'eloigne des photos."""
    fin = os.path.join(travail, "affine.glb")
    try:
        r = affinage.affine(brut, cadres, cams, reliefs, fin, os.path.join(travail, "affinage"), faces, texture,
                            bat=lambda s: suivi(.62 + .18 * min(s / 400, .97), tr(f"Relief refait d'apres les photos ({s:.0f} s, 2 a 7 min en tout)",
                                                                                               f"Redoing the relief from the photos ({s:.0f} s, 2 to 7 min in all)")))
        masques = {v: c.masque(512) for v, c in cadres.items()}
        avant, apres = (contour_commun(f, cams, masques) for f in (brut, fin))
        infos["affinage"] = {**r, "contour": [round(avant, 4), round(apres, 4)], "garde": bool(apres > avant - .015)}
        return fin if infos["affinage"]["garde"] else brut
    except Exception as e:
        traceback.print_exc()
        infos["affinage"] = {"garde": False, "erreur": f"{type(e).__name__}: {e}"[:300]}
        return brut


def contour_commun(chemin, cams, masques):
    V, F = lis_glb(chemin)
    vus = {v: silhouette(V, F, cams[v])[0] for v in masques}
    return float(np.mean([(vus[v] & m).sum() / max((vus[v] | m).sum(), 1) for v, m in masques.items()]))


def photos_des_fentes(cadres, cams, reliefs, chemin, cote=1024):
    """Ce que montre chaque image (couleurs, orientation de la surface, contour) et sa camera, pour fentes.py dans ComfyUI."""
    r = {"vues": np.array(list(cadres))}
    for v, c in cadres.items():
        image = np.asarray(c.coupe(c.image, cote), np.float32) / 255
        relief = Image.open(reliefs[v]).convert("RGB").resize((cote, cote), Image.BILINEAR)
        r.update({f"{v}_c2w": np.array(cams[v]["c2w"], np.float32), f"{v}_fov": np.float32(cams[v]["fov"]), f"{v}_relief": np.asarray(relief),
                  f"{v}_couleur": np.log(image[..., :3] + .05).astype(np.float16), f"{v}_masque": c.masque(cote)})
    np.savez(chemin, **r)


def fabrique(images, reference, sortie, graine=0, essais=None, faces=400000, texture=4096, suivi=lambda part, texte: None, travail=None,
             reglages=None, appareils=None, arret_si_inverse=False):
    """images : {vue: image detouree (RGBA)}, avec au moins "front" ; les autres noms sont dans cameras.VUES.
    reference : maillage trimesh de Hunyuan3D-2 (repere GLB), pour la pose de l'objet. None : Pixal3D se passe de lui (voir repere).
    sortie : fichier GLB a ecrire. Renvoie un dictionnaire de mesures.
    appareils : {vue: position exacte de l'appareil photo}, si on la connait (cf. liens.py).
    arret_si_inverse : leve CotesInverses si gauche et droite sont echangees, pour que l'appelant refasse la reference."""
    t0, infos, garde = time.time(), {"temps": {}}, travail is not None
    travail = travail or tempfile.mkdtemp(prefix="photofacette_fidelite_")
    note = lambda nom, t: infos["temps"].__setitem__(nom, round(time.time() - t, 1))
    ref = None if reference is None else cameras.points_surface(cameras.vers_pixal(reference.vertices), np.asarray(reference.faces), 40000)
    toutes = {v: images[v].convert("RGBA") for v in cameras.VUES if v in images}
    images = dict([(v, im) for v, im in toutes.items() if v not in ("top", "bottom")][:SCULPTE])
    autres = {v: im for v, im in toutes.items() if v not in images}
    boite0 = boite_connue(toutes, appareils) if len(toutes) > 1 else None
    connus = infos["appareils_connus"] = boite0 is not None
    try:
        with pixal3d.Atelier(os.path.join(travail, "pixal3d")) as a:
            note("demarrage", t0)
            t = time.time()
            suivi(.05, tr("Mesure de la perspective des images", "Measuring the perspective of the pictures"))
            mesurees = images if connus else toutes
            for v, im in mesurees.items():  # image entiere : la perspective se lit mal sur une image recadree
                fond = Image.new("RGBA", im.size, "white")
                fond.alpha_composite(im)
                fond.thumbnail((1536, 1536))
                fond.convert("RGB").save(os.path.join(a.entrees, f"entiere_{v}.png"))
            r = a.calcule(pixal3d.g_mesures({v: f"entiere_{v}.png" for v in mesurees}))
            champs = {v: float(np.clip(float(r[f"champ_{v}"]["text"][0]), 8, 75)) for v in mesurees}
            focales = {v: im.width / 2 / math.tan(math.radians(champs[v]) / 2) for v, im in mesurees.items()}
            normales = {v: a.fichier(f"normales_{v}") for v in images}
            profondeurs = {v: os.path.join(a.sorties, f"profondeur_{v}.npy") for v in images}
            if connus:
                cams, cadres = connue(images, appareils, boite0)
            elif len(images) == 1:
                cadres = {"front": Cadre(images["front"])}
                cams = {"front": pixal3d.de_face(cadres["front"].champ(focales["front"]))}
            else:  # d'abord sur la forme rapide, puis sur une premiere ebauche, bien plus proche des images
                if ref is None:
                    infos["cotes_echanges"], infos["mesures"], cams, cadres = repere(a, images, focales, normales, graine, infos, suivi)
                    if infos["cotes_echanges"]:
                        images, focales, normales, profondeurs, autres = (echange(d) for d in (images, focales, normales, profondeurs, autres))
                else:
                    infos["mesures"], cams, cadres = cale(ref, images, focales)
                if ref is not None and any("left" in v or "right" in v for v in images):  # "gauche" : celle de l'objet ou la mienne ? les contours tranchent
                    images2, focales2 = echange(images), echange(focales)
                    essai = cale(ref, images2, focales2)
                    infos["cotes_echanges"] = bool(contour(essai[0]) > contour(infos["mesures"]) + .02)
                    if infos["cotes_echanges"] and arret_si_inverse:
                        raise CotesInverses
                    if infos["cotes_echanges"]:
                        images, focales, normales, profondeurs = images2, focales2, echange(normales), echange(profondeurs)
                        autres = echange(autres)
                        infos["mesures"], cams, cadres = essai
                ebauches(a, cadres, cams, normales, [graine], "essai")
                V, F = lis_glb(a.fichier(f"essai_{graine}"))
                autour = {v: (m["azimut"], m["elevation"]) for v, m in infos["mesures"].items()}
                mesures, cams2, cadres2 = cale(cameras.points_surface(V, F, 40000), images, focales, autour)
                infos["contours_cales"] = [round(float(contour(ms)), 4) for ms in (infos["mesures"], mesures)]
                if contour(mesures) > contour(infos["mesures"]):
                    infos["mesures"], cams, cadres = mesures, cams2, cadres2
                if (reglages or {}).get("symetrie", True) and (reglages or {}).get("jumelles", True):
                    infos["jumelles"], infos["symetrie"] = jumelles(a.fichier(f"essai_{graine}"), images, cadres, cams)
            infos["champs"] = {v: round(c["fov"], 1) for v, c in cams.items()}
            note("cameras", t)

            t = time.time()
            cadres_plus, cams_plus = {}, {}
            graines = [graine + i for i in range(essais or ESSAIS[len(images)])]
            suivi(.15, tr(f"{len(graines)} ebauches, pour garder la plus fidele", f"{len(graines)} rough shapes, to keep the most faithful"))
            avant = None
            for tour in range(3):
                notes = ebauches(a, cadres, cams, normales, graines)
                formes = {s: a.fichier(f"ebauche_{s}") for s in graines}
                if len(images) == 1:
                    longueur, accord = profondeur_ebauches(formes.values(), cams["front"], cadres["front"], profondeurs["front"])
                    infos.setdefault("longueurs", []).append([round(longueur, 2), round(accord, 2)])
                    if avant and longueur > ETIRE * avant[0] and accord < ACCORD_MIN:
                        # avec plus de place, l'IA n'a fait qu'etirer l'objet et la photo dit le contraire : retour au cadrage d'avant
                        _, notes, formes, cams, cadres = avant
                        cadres["front"].noir().save(os.path.join(a.entrees, "vue_front.png"))
                        infos["recul_annule"] = True
                        infos["recadrages"] = tour - 1
                        break
                    avant = longueur, notes, formes, cams, cadres
                elif not connus:
                    note_max = max(sum(n) for n in notes.values())
                    if avant and note_max < avant[0]:
                        # avec plus de place, l'IA a surtout invente (faux museau, fausse queue) : les photos disent non, retour au cadrage d'avant
                        _, notes, formes, cams, cadres = avant
                        for v, c in cadres.items():
                            c.noir().save(os.path.join(a.entrees, f"vue_{v}.png"))
                        infos["recul_annule"] = True
                        infos["recadrages"] = tour - 1
                        break
                    avant = note_max, notes, formes, cams, cadres
                boite = depasse(list(formes.values())) if tour < 2 else None
                if boite is None:
                    break
                suivi(.2, tr("L'objet depasse du cadre de travail : nouvelles ebauches, plus au large",
                             "The object does not fit in the frame: new rough shapes, with more room"))
                if connus:  # de l'unite du cube a celle des appareils
                    centre, k = (boite0[0] + boite0[1]) / 2, 1 / MARGE / (boite0[1] - boite0[0]).max()
                    boite0 = tuple(b / k + centre for b in boite)
                    cams, cadres = connue(images, appareils, boite0)
                else:
                    cams, cadres = recadre(images, cams, cadres, boite)
                infos["recadrages"] = tour + 1
            choix, ecarts = choisis(notes, formes if len(images) == 1 else None, ref)
            infos["ebauches"] = {s: [round(float(z), 3) for z in n] for s, n in notes.items()}
            infos["choix"] = choix
            if ecarts:
                infos["desaccord"] = {s: [round(float(z), 3) for z in e] for s, e in ecarts.items()}
            sculpte = dict(cadres), dict(cams)
            for v in infos.get("jumelles", []):
                del cadres[v], cams[v]
            profondeur_photo = lis_profondeur(cadres["front"], profondeurs["front"])
            if autres and connus:
                cams_plus, cadres_plus = connue(autres, appareils, boite0)
            elif autres:  # placees une par une autour de l'ebauche gardee, bien plus fidele que la forme rapide
                suivi(.27, tr(f"Placement des {len(autres)} vues en plus", f"Placing the {len(autres)} extra views"))
                P = cameras.points_surface(*lis_glb(formes[choix]), 40000)
                loin = np.mean([np.linalg.norm(np.array(c["c2w"])[:3, 3]) for c in cams.values()])
                infos["en_plus"] = cameras.place(P, autres, focales, loin)
                infos["vues_ignorees"] = [v for v, m in infos["en_plus"].items() if m["contour"] < RECONNUE]
                for v, m in infos["en_plus"].items():
                    if v not in infos["vues_ignorees"]:
                        c = cadres_plus[v] = Cadre(autres[v], m["cx"], m["cy"])
                        cams_plus[v] = pixal3d.camera(m["azimut"], m["elevation"], m["distance"], c.champ(m["px_par_unite"] * m["distance"]))
            for v, c in {**cadres, **cadres_plus}.items():
                fond = Image.new("RGBA", (1024, 1024), "white")
                fond.alpha_composite(c.coupe(c.image, 1024, fond=(255, 255, 255, 0)))
                fond.convert("RGB").save(os.path.join(a.entrees, f"objet_{v}.png"))
            a.calcule(pixal3d.g_reliefs({v: f"objet_{v}.png" for v in (*cadres, *cadres_plus)}))
            reliefs = {v: a.fichier(f"relief_{v}") for v in (*cadres, *cadres_plus)}
            note("ebauches", t)

            t = time.time()
            suivi(.3, tr("Sculpture en haute definition", "Sculpting in high definition"))
            ecart, (k, R, d) = (1., (1., np.eye(3), 0.)) if ref is None else cameras.pose(cameras.points_surface(*lis_glb(formes[choix]), 15000), ref)
            if ecart < ECART_MAX:  # la reference dira si un creux de la sculpture doit etre rempli
                np.savez(os.path.join(a.entrees, pixal3d.REFERENCE), f=np.asarray(reference.faces),
                         v=cameras.vers_glb((cameras.vers_pixal(reference.vertices) - d) / k @ R).astype(np.float32))
            if (reglages or {}).get("fentes", True):
                photos_des_fentes({**cadres, **cadres_plus}, {**cams, **cams_plus}, reliefs, os.path.join(a.entrees, pixal3d.PHOTOS))
            a.calcule(pixal3d.g_modele({v: f"vue_{v}.png" for v in sculpte[0]}, sculpte[1], choix, faces, texture),
                      bat=lambda s: suivi(.3 + .32 * min(s / 240, .97), tr(f"Sculpture en haute definition ({s:.0f} s, 1 a 5 min en tout)",
                                                                                      f"Sculpting in high definition ({s:.0f} s, 1 to 5 min in all)")))
            brut = os.path.join(travail, "brut.glb")
            shutil.copy(a.fichier("modele"), brut)
            note("sculpture", t)

        # une seule image : Direct3D-V3 troue ce qu'elle ne montre pas et s'eloigne du contour (peluche : .978 -> .965)
        if (reglages or {}).get("affinage", True) and len(cadres) + len(cadres_plus) > 1 and not affinage.manque():
            t = time.time()
            if connus:  # deja grave d'apres les photos, le modele guide mieux Direct3D-V3 : relief .685 contre .656 sur le chevalier
                suivi(.62, tr("Details graves d'apres les photos (2 a 3 min)", "Carving details from the photos (2 to 3 min)"))
                brut = pregrave(brut, lambda fin: finition(brut, cadres, cams, cadres_plus, cams_plus, reliefs, ref, profondeur_photo, fin,
                                                           texture, travail, {}, reglages, connus), travail)
            suivi(.62, tr("Relief refait d'apres les photos (Direct3D-V3)", "Redoing the relief from the photos (Direct3D-V3)"))
            brut = affine(brut, {**cadres, **cadres_plus}, {**cams, **cams_plus}, reliefs, travail, faces, texture, infos, suivi)
            note("relief", t)

        t = time.time()
        suivi(.8, tr("Report des vraies couleurs", "Applying the real colours"))
        finition(brut, cadres, cams, cadres_plus, cams_plus, reliefs, ref, profondeur_photo, sortie, texture, travail, infos, reglages, connus)
        note("couleurs", t)
        infos["temps"]["total"] = round(time.time() - t0, 1)
        return infos
    finally:
        if not garde:
            shutil.rmtree(travail, ignore_errors=True)
