"""
Polissage d'un modele GLB : enleve le grain, les micro-bosses, les petits plis et les pics, garde les aretes et les vrais details.

Le grain vient de deux endroits, traites tous les deux : la forme (orientation des triangles) et l'image de relief fin posee dessus.
Un rivet a la taille d'une bosse parasite ; ce qui les distingue est la couleur : un vrai detail se voit aussi en couleur.
Le depliage, les couleurs et la matiere du fichier ne sont pas touches ; le modele d'origine non plus (nouveau fichier).

    python polissage.py modele.glb poli.glb [force de 0 a 2, 1 = normal]
"""
import io
import json
import math
import struct
import sys

import cv2
import numpy as np
import torch
from PIL import Image

import relief
from langue import tr
from relief import rampe, unite

GRAIN = .0065   # taille, en part de l'objet, au-dessous de laquelle une bosse sans couleur propre est un defaut
ARETE = .12     # changement d'orientation d'un triangle a l'autre au-dela duquel c'est une arete
BOUGE = .012    # deplacement maximal, en part de l'objet : enlever du grain n'en demande jamais plus


def froisse(s, rayon):
    """Part de 0 a 1 : petits plis ou la surface part dans tous les sens alors qu'elle est calme tout autour."""
    n = s.normales()
    t = s.lisse(torch.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2, n[:, 0] * n[:, 1], n[:, 0] * n[:, 2], n[:, 1] * n[:, 2]], 1), rayon)
    # plus petite valeur propre (formule directe) ; une arete n'a que deux orientations : 0 ; un pli chiffonne, trois
    q = t[:, :3].mean(1)
    x, y, z, (u, v, w) = t[:, 0] - q, t[:, 1] - q, t[:, 2] - q, t[:, 3:].T
    p = ((x * x + y * y + z * z + 2 * (u * u + v * v + w * w)) / 6).sqrt().clamp(min=1e-9)
    det = x * (y * z - w * w) - u * (u * z - w * v) + v * (u * w - y * v)
    epars = (q + 2 * p * torch.cos(torch.acos((det / (2 * p ** 3)).clamp(-1, 1)) / 3 + 2 * math.pi / 3))[:, None]
    calme = s.lisse(n, 3 * rayon).norm(dim=1, keepdim=True)
    return s.lisse(rampe(epars, .02, .06) * rampe(calme, .6, .8), rayon * .5)


def oriente(s, rayon, tours=3):
    """Orientation de chaque triangle sans ce qui est plus petit que `rayon` ; les aretes restent vives (filtre a guide roulant)."""
    f = s.f
    a = torch.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2).sort(1).values
    cle, ordre = (a[:, 0] * len(s.p) + a[:, 1]).sort()
    k = torch.where(cle[1:] == cle[:-1])[0]
    i, j = ordre[k] // 3, ordre[k + 1] // 3  # triangles qui partagent une arete
    c = s.p[f].mean(1)  # un modele fait main a de grands triangles : ce sont ses formes, pas du grain
    proches = torch.exp(-((c[i] - c[j]).norm(dim=1, keepdim=True) / (1.5 * rayon)) ** 4)
    n, aire = s.triangles()
    guide = unite(s.lisse(s.normales(), rayon))
    guide = unite(guide[f].mean(1))
    fois = max(2, int(2 * rayon ** 2 / (.25 * s.pas2)))
    for _ in range(tours):
        w = torch.exp(-((guide[i] - guide[j]).norm(dim=1, keepdim=True) / ARETE) ** 2) * proches
        x, wi, wj = n.clone(), w * aire[j], w * aire[i]
        somme = aire.clone().index_add_(0, i, wi).index_add_(0, j, wj).clamp(min=1e-20)
        for _ in range(fois):
            x = (x * aire).index_add_(0, i, wi * x[j]).index_add_(0, j, wj * x[i]) / somme
        guide = unite(x)
    return guide


def polit_surface(s, force=1., detail=None):
    """Polit la surface s sur place. detail (0 a 1 par sommet) : a garder tel quel."""
    depart, place = s.p.clone(), s.place()
    garde = torch.zeros(len(s.p), 1, device=s.p.device) if detail is None else detail
    e = (s.p[s.a] - s.p[s.b]).norm(dim=1, keepdim=True)
    maille = torch.zeros_like(garde).index_add_(0, s.a, e).index_add_(0, s.b, e) / s.degre
    pli = froisse(s, .004 * s.taille) * (1 - garde) * rampe(maille, .012 * s.taille, .007 * s.taille) * min(force, 1)
    for _ in range(int(20 * max(force, .5))):
        v = torch.zeros_like(s.p).index_add_(0, s.a, s.p[s.b]).index_add_(0, s.b, s.p[s.a]) / s.degre
        s.p = s.p + pli * (v - s.p)
    n, _ = s.triangles()
    k = garde[s.f].mean(1)
    but = unite(oriente(s, GRAIN * force ** .5 * s.taille) * (1 - k) + n * k)
    s.p = s.suit(but, s.p.clone(), .05 * s.taille)
    s.retient(depart, place)
    d = s.p - depart
    s.p = depart + d * (BOUGE * s.taille / d.norm(dim=1, keepdim=True).clamp(min=1e-20)).clamp(max=1)
    return (s.p - depart).norm(dim=1) / s.taille, pli


def details(s, couleur):
    """Ou la couleur change nettement a l'echelle d'un rivet : couleur (0 a 1) par sommet."""
    d = (couleur - s.lisse(couleur, .012 * s.taille)).norm(dim=1, keepdim=True)
    return s.lisse(rampe(d, .06, .16), .004 * s.taille).mul(1.5).clamp(0, 1)


# ---------------------------------------------------------------- fichier GLB

class Glb:
    """Lit un GLB, remplace des morceaux de ses donnees et le reecrit ; tout le reste est garde tel quel."""

    def __init__(self, chemin):
        with open(chemin, "rb") as f:
            b = f.read()
        if b[:4] != b"glTF":
            raise ValueError(tr("ce n'est pas un fichier GLB", "this is not a GLB file"))
        n = struct.unpack("<I", b[12:16])[0]
        self.j = json.loads(b[20:20 + n])
        self.vues, bloc = [], b[28 + n:]
        for v in self.j["bufferViews"]:
            i = v.get("byteOffset", 0)
            self.vues.append(bytearray(bloc[i:i + v["byteLength"]]))

    def tableau(self, k):
        a = self.j["accessors"][k]
        type_ = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        if self.j["bufferViews"][a["bufferView"]].get("byteStride", n * type_().nbytes) != n * type_().nbytes or "sparse" in a:
            raise ValueError(tr("GLB range d'une facon non prevue", "this GLB file is laid out in an unsupported way"))
        return np.frombuffer(self.vues[a["bufferView"]], type_, a["count"] * n, a.get("byteOffset", 0)).reshape(-1, n)

    def remplace(self, k, x):
        a = self.j["accessors"][k]
        x, i = np.ascontiguousarray(x, np.float32), a.get("byteOffset", 0)
        self.vues[a["bufferView"]][i:i + x.nbytes] = x.tobytes()
        if "min" in a:
            a["min"], a["max"] = x.min(0).tolist(), x.max(0).tolist()

    def image(self, texture):
        im = self.j["images"][self.j["textures"][texture]["source"]]
        return Image.open(io.BytesIO(bytes(self.vues[im["bufferView"]])))

    def remplace_image(self, texture, image):
        im, f = self.j["images"][self.j["textures"][texture]["source"]], io.BytesIO()
        jpeg = im.get("mimeType") == "image/jpeg"
        image.save(f, "JPEG" if jpeg else "PNG", **({"quality": 95, "subsampling": 0} if jpeg else {}))
        self.vues[im["bufferView"]] = bytearray(f.getvalue())

    def ecrit(self, chemin):
        bloc = bytearray()
        for v, d in zip(self.j["bufferViews"], self.vues):
            bloc += b"\0" * (-len(bloc) % 4)
            v["byteOffset"], v["byteLength"] = len(bloc), len(d)
            bloc += d
        bloc += b"\0" * (-len(bloc) % 4)
        self.j["buffers"] = [{"byteLength": len(bloc)}]
        t = json.dumps(self.j, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        with open(chemin, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(t) + len(bloc)) + struct.pack("<I4s", len(t), b"JSON") + t
                    + struct.pack("<I4s", len(bloc), b"BIN\0") + bloc)


def adoucit_relief(image, force):
    """L'image de relief fin sans son grain : les petites variations s'effacent, les traits francs restent."""
    n = np.asarray(image.convert("RGB"), np.float32)
    d = max(3, round(n.shape[0] / 4096 * 9 * force ** .5)) | 1
    x = n
    for _ in range(2):
        x = cv2.bilateralFilter(x, d, 26 * force ** .5, d / 2.5)
    v = (x - 127.5) / 127.5
    v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)
    return Image.fromarray((v * 127.5 + 127.5).clip(0, 255).round().astype(np.uint8))


def polit(entree, sortie, force=1., dev=None):
    """Polit le modele `entree` et ecrit `sortie`. Renvoie un compte rendu en une phrase."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    g, bilan = Glb(entree), []
    faits = set()
    for prim in (p for m in g.j["meshes"] for p in m["primitives"]):
        at = prim["attributes"]
        if prim.get("mode", 4) != 4 or "indices" not in prim or at["POSITION"] in faits:
            continue
        faits.add(at["POSITION"])
        pos, tri = g.tableau(at["POSITION"]).astype(np.float64), g.tableau(prim["indices"]).reshape(-1, 3).astype(np.int64)
        pas = np.ptp(pos, 0).max() * 1e-6
        _, premier, soude = np.unique(np.round(pos / pas).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        soude = soude.reshape(-1)
        s, detail = relief.Surface(pos[premier], soude[tri], dev), None
        matiere = g.j.get("materials", [{}])[prim.get("material", 0)] if "material" in prim else {}
        base = matiere.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if base and "TEXCOORD_0" in at:
            im = g.image(base["index"]).convert("RGB")
            im.thumbnail((1024, 1024), Image.BOX)
            im, uv = np.asarray(im, np.float32) / 255, g.tableau(at["TEXCOORD_0"])
            h, l = im.shape[:2]
            c = im[np.clip((uv[:, 1] % 1 * h).astype(int), 0, h - 1), np.clip((uv[:, 0] % 1 * l).astype(int), 0, l - 1)]
            nb = np.bincount(soude)[:, None]
            c = np.stack([np.bincount(soude, c[:, q]) for q in range(3)], 1) / nb
            detail = details(s, torch.as_tensor(c, dtype=torch.float32, device=dev))
        d, pli = polit_surface(s, force, detail)
        g.remplace(at["POSITION"], s.p.cpu().numpy()[soude])
        if "NORMAL" in at:
            g.remplace(at["NORMAL"], s.normales().cpu().numpy()[soude])
        relief_fin = matiere.get("normalTexture")
        if relief_fin and ("n", relief_fin["index"]) not in faits:
            faits.add(("n", relief_fin["index"]))
            g.remplace_image(relief_fin["index"], adoucit_relief(g.image(relief_fin["index"]), force))
        touche, median, maxi = float((d > .0002).float().mean()), float(d.median()), float(d.max())
        garde = float((detail > .5).float().mean()) if detail is not None else 0
        bilan.append(tr(f"{len(tri)} triangles, {touche:.0%} des points retouches, deplacement median {median:.2%} et au plus {maxi:.1%} "
                        f"de l'objet, details gardes {garde:.0%}",
                        f"{len(tri)} triangles, {touche:.0%} of the points adjusted, median move {median:.2%} and at most {maxi:.1%} "
                        f"of the object, details kept {garde:.0%}"))
    if not bilan:
        raise ValueError(tr("aucune surface a polir dans ce fichier", "no surface to smooth in this file"))
    g.ecrit(sortie)
    return " ; ".join(bilan)


if __name__ == "__main__":
    print(polit(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.))
