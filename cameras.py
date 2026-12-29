"""
Retrouve la position de l'appareil photo de chaque vue, en superposant le contour d'une forme de reference a celui
de l'image. Sert au mode "Fidelite maximale" : des photos prises "a peu pres" de face, de cote et de dos ne sont
jamais a 90 degres exactement, et leur perspective compte.

Repere : Z en haut, l'avant de l'objet regarde vers -Y (celui de Pixal3D).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

# azimut et hauteur attendus ; plusieurs possibilites quand rien n'oblige a tenir l'image dans un sens precis (dessus, dessous) ou
# quand on peut confondre la gauche et la droite
NOMINAL = {"front": [(0., 5.)], "left": [(90., 5.)], "back": [(180., 5.)], "right": [(270., 5.)],
           "front_left": [(45., 12.), (315., 12.)], "back_left": [(135., 12.), (225., 12.)],
           "back_right": [(225., 12.), (135., 12.)], "front_right": [(315., 12.), (45., 12.)],
           "top": [(a, 80.) for a in (0., 180., 90., 270.)], "bottom": [(a, -80.) for a in (0., 180., 90., 270.)]}
VUES = tuple(NOMINAL)
N = 192  # cote des petites images ou l'on compare les contours


def vers_pixal(v):
    """Repere d'un GLB (Y en haut, avant = +Z) -> repere de travail."""
    v = np.asarray(v, float)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)


def vers_glb(p):
    """L'inverse de vers_pixal (les maillages de ComfyUI sont aussi dans le repere GLB)."""
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


def points_surface(sommets, faces, n, graine=0):
    """n points repartis au hasard sur la surface."""
    g = np.random.default_rng(graine)
    t = sommets[faces]
    aire = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    k = g.choice(len(faces), n, p=aire / aire.sum())
    a, b = np.sqrt(g.random(n)), g.random(n)
    return t[k, 0] * (1 - a)[:, None] + t[k, 1] * (a * (1 - b))[:, None] + t[k, 2] * (a * b)[:, None]


# ---------------------------------------------------------------- cameras par les contours

class _Contour:
    """Le contour d'une image, reduit a N x N, et de quoi revenir aux pixels d'origine."""

    def __init__(self, image, dev):
        a = np.asarray(image.convert("RGBA"))[..., 3] > 128
        h, l = a.shape
        self.k = N / max(l, h) * .92
        petit = Image.fromarray((a * 255).astype(np.uint8)).resize((max(1, round(l * self.k)), max(1, round(h * self.k))), Image.BOX)
        self.ox, self.oy = (N - petit.width) // 2, (N - petit.height) // 2
        fond = Image.new("L", (N, N))
        fond.paste(petit, (self.ox, self.oy))
        self.masque = torch.tensor(np.asarray(fond) > 127, device=dev)
        y, x = torch.where(self.masque)
        self.boite = [float(v) for v in (x.min(), y.min(), x.max() + 1, y.max() + 1)]


def _contours(P, q):
    """Contours des points P vus par les cameras q : azimut, elevation, distance, pixels par unite, decalages x et y."""
    az, el, D, s, tx, ty = q.T[..., None]
    X, Y, Z = P.T
    x, prof = X * az.cos() + Y * az.sin(), X * az.sin() - Y * az.cos()  # prof : vers l'appareil
    y, prof = Z * el.cos() - prof * el.sin(), Z * el.sin() + prof * el.cos()
    m = D / (D - prof).clamp(min=.05)
    u, v = (x * m * s + tx).long(), (-y * m * s + ty).long()
    ok = (u >= 0) & (u < N) & (v >= 0) & (v < N)
    B = len(q)
    im = torch.zeros(B * N * N, device=P.device)
    im[(torch.arange(B, device=P.device)[:, None] * N * N + v.clamp(0, N - 1) * N + u.clamp(0, N - 1))[ok]] = 1
    im = F.max_pool2d(im.view(B, 1, N, N), 3, 1, 1)  # ferme les petits trous entre les points
    return (-F.max_pool2d(-im, 3, 1, 1))[:, 0] > .5


def _accord(P, q, masque):
    r = torch.cat([_contours(P, b) for b in q.split(48)])
    return (r & masque).flatten(1).sum(1) / (r | masque).flatten(1).sum(1)


def _depart(P, c, az, el, D):
    """Echelle et centre qui donnent a P, vu de (az, el), la taille du contour. Une tete de poisson vue d'un peu haut est bien plus
    haute que le poisson : l'epaisseur de l'objet ne suffit pas."""
    x = P[:, 0] * math.cos(az) + P[:, 1] * math.sin(az)
    prof = P[:, 0] * math.sin(az) - P[:, 1] * math.cos(az)
    y, prof = P[:, 2] * math.cos(el) - prof * math.sin(el), P[:, 2] * math.sin(el) + prof * math.cos(el)
    m = D / (D - prof).clamp(min=.05)
    (xa, xb), (ya, yb) = [(float(z.min()), float(z.max())) for z in (x * m, y * m)]
    x0, y0, x1, y1 = c.boite
    s = math.sqrt((x1 - x0) / max(xb - xa, 1e-3) * (y1 - y0) / max(yb - ya, 1e-3))
    return [az, el, D, s, (x0 + x1 - s * (xa + xb)) / 2, (y0 + y1 + s * (ya + yb)) / 2]


def _cherche(P, c, az0, el0, D, tours=9, essais=128, large=1.):
    """Recherche aleatoire resserree (methode de l'entropie croisee) autour d'une position attendue. Quand la hauteur de la photo est
    inconnue (large >= 1), plusieurs departs : sur un objet long, un seul reste souvent coince loin de la bonne position."""
    dev = P.device
    a, cote = math.radians(az0), abs(el0) <= 40  # cote : photo prise autour de l'objet, ni du dessus ni du dessous
    plusieurs = large >= 1 and cote
    mini = torch.tensor([.002, .002, 0, .1, .1, .1], device=dev)

    def resserre(mu, sg, mieux, g, n):
        for _ in range(n):
            q = mu + sg * torch.randn(essais, 6, device=dev, generator=g)
            q[0] = mieux[1]
            el = q[:, 1]
            # legere preference pour la position attendue : departage les objets presque symetriques
            v = _accord(P, q, c.masque) - .02 * ((q[:, 0] - a) / .35) ** 2
            if plusieurs:  # vu de cote, un objet plat a le meme contour d'un peu haut et d'un peu bas : on photographie plutot d'un peu haut
                v -= .02 * ((el - math.radians(12)) / .35) ** 2
            if cote:  # personne ne prend une photo de face ou de cote a la verticale
                v -= .06 * (((el - math.radians(45)).clamp(min=0) + (math.radians(-20) - el).clamp(min=0)) / .35) ** 2
            o = v.argsort(descending=True)[:14]
            if float(v[o[0]]) > mieux[0]:
                mieux = (float(v[o[0]]), q[o[0]].clone())
            mu, sg = q[o].mean(0), torch.maximum(q[o].std(0) * 1.25, mini)
            sg[2] = 0
        return mu, sg, mieux, g

    pistes = []
    for h in sorted({el0, 0., 15., 30.}) if plusieurs else [el0]:
        mu = torch.tensor(_depart(P, c, a, math.radians(h), D), device=dev)
        sg = torch.tensor([.17 * large, .15 * large, 0, float(mu[3]) * .1, 7., 6.], device=dev)
        pistes.append(resserre(mu, sg, (-1., mu), torch.Generator(dev).manual_seed(0), 3 if plusieurs else tours))
    if plusieurs:  # les deux plus prometteuses vont au bout
        pistes = [resserre(*z, tours - 3) for z in sorted(pistes, key=lambda z: -z[2][0])[:2]]
    return max((z[2] for z in pistes), key=lambda z: z[0])


def mesure(points, images, focales=None, attendu=None, distances=(1.3, 1.6, 2.0, 2.6, 3.4, 4.6, 7.0), dev="cuda", large=None):
    """points : surface de la forme de reference, de taille 1 et centree ; images : {vue: image detouree}.
    focales : focale de chaque image en pixels, estimee par MoGe : departage les distances quand le contour ne suffit pas.
    attendu : {vue: (azimut, elevation)} si on les connait deja a peu pres (la recherche est alors plus serree, sauf si large = 1).
    Renvoie {vue: (azimut, elevation, distance, contour)} et le cadrage de chaque image, en unites de l'objet."""
    P = torch.tensor(points, dtype=torch.float32, device=dev)
    cs = {v: _Contour(im, dev) for v, im in images.items()}
    essais = {}
    for D in distances:  # meme distance pour toutes les vues : la perspective se voit surtout ensemble
        essais[D] = {v: _cherche(P, c, *(attendu[v] if attendu else NOMINAL[v][0]), D, large=large or (.5 if attendu else 1.)) for v, c in cs.items()}
    notes = {d: np.mean([r[0] for r in e.values()]) for d, e in essais.items()}
    if focales:  # distance d'apres MoGe = focale / pixels par unite
        for d, e in essais.items():
            prevu = np.median([focales[v] * cs[v].k / float(e[v][1][3]) for v in e])
            notes[d] -= .02 * math.log2(d / prevu) ** 2
    D = max(notes, key=notes.get)
    r = {}
    for v, c in cs.items():
        note, q = _cherche(P, c, math.degrees(essais[D][v][1][0]), math.degrees(essais[D][v][1][1]), D, 7, 160, .3)
        note, q = max((note, q), essais[D][v], key=lambda z: z[0])
        az, el, _, s, tx, ty = (float(z) for z in q)
        r[v] = {"azimut": math.degrees(az), "elevation": math.degrees(el), "distance": D, "contour": float(_accord(P, q[None], c.masque)[0]),
                "px_par_unite": s / c.k, "cx": (tx - c.ox) / c.k, "cy": (ty - c.oy) / c.k}  # en pixels de l'image d'origine
    return r, {d: round(float(z), 4) for d, z in notes.items()}


def place(points, images, focales, distance, dev="cuda"):
    """Camera de vues supplementaires, une par une, autour d'une forme deja fidele (repere et unites de `points`, distance des
    autres vues comprise). Renvoie {vue: mesure}, comme mesure()."""
    P = torch.tensor(points, dtype=torch.float32, device=dev)
    r = {}
    for v, image in images.items():
        c, essais = _Contour(image, dev), []
        for i, depart in enumerate(NOMINAL[v]):
            for d in (.75, 1., 1.35):
                note, q = _cherche(P, c, *depart, distance * d, 7, large=1.6)
                prevu = focales[v] * c.k / float(q[3])  # distance d'apres MoGe
                essais.append((note - .01 * (i > 0) - .01 * math.log2(distance * d / prevu) ** 2, note, q, d))
        _, note, q, d = max(essais, key=lambda z: z[0])
        note, q = max((note, q), _cherche(P, c, math.degrees(q[0]), math.degrees(q[1]), distance * d, 7, 160, .3), key=lambda z: z[0])
        az, el, D, s, tx, ty = (float(z) for z in q)
        r[v] = {"azimut": math.degrees(az), "elevation": math.degrees(el), "distance": D, "contour": float(_accord(P, q[None], c.masque)[0]),
                "px_par_unite": s / c.k, "cx": (tx - c.ox) / c.k, "cy": (ty - c.oy) / c.k}
    return r


def enveloppe(masques, appareils, taille=192, dev="cuda"):
    """Appareils connus : boite (bas, haut) de l'objet, d'apres le volume que tous les contours permettent.
    masques : {vue: image de transparence carree}. Renvoie aussi l'accord entre ce volume et chaque contour (1 = positions exactes)."""
    c = {v: torch.tensor(np.array(a["c2w"]), dtype=torch.float32, device=dev) for v, a in appareils.items()}
    m = {v: torch.tensor(np.asarray(masques[v], np.float32) / 255 > .5, device=dev) for v in c}
    demi = max(float(x[:3, 3].norm()) * math.tan(math.radians(a["fov"]) / 2) for x, a in zip(c.values(), appareils.values()))
    lo, hi = np.full(3, -demi), np.full(3, demi)

    def projette(X, v):
        q = (X - c[v][:3, 3]) @ c[v][:3, :3]
        f, n = .5 / math.tan(math.radians(appareils[v]["fov"]) / 2), len(m[v])
        return ((q[..., :2] / -q[..., 2:] * f * torch.tensor([1., -1.], device=dev) + .5) * n).long()

    for _ in range(2):  # une fois en gros, une fois serre
        g = [torch.linspace(float(a), float(b), taille, device=dev) for a, b in zip(lo, hi)]
        X = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        plein = torch.ones(len(X), dtype=torch.bool, device=dev)
        for v, k in m.items():
            p = projette(X, v)
            dans = ((p >= 0) & (p < len(k))).all(1)
            p = p.clamp(0, len(k) - 1)
            plein &= dans & k[p[:, 1], p[:, 0]]
        if not plein.any():
            return None, {v: 0. for v in m}
        pas = (hi - lo) / (taille - 1)
        P = X[plein]
        lo, hi = P.amin(0).cpu().numpy() - pas, P.amax(0).cpu().numpy() + pas
    accords = {}
    for v, k in m.items():
        r = torch.zeros(128, 128, device=dev)
        p = (projette(P, v) * 128 // len(k)).clamp(0, 127)
        r[p[:, 1], p[:, 0]] = 1
        t = torch.nn.functional.adaptive_avg_pool2d(k[None, None].float(), 128)[0, 0] > .5
        r = r > 0
        accords[v] = float((r & t).sum() / (r | t).sum())
    return (lo + pas, hi - pas), accords


# ---------------------------------------------------------------- superposition de deux formes

def rotation(lacet, bascule):
    a, b = np.radians([lacet, bascule])
    return (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]))


def _icp(A, B, T, tours):
    """Affine la similitude (echelle, rotation, decalage) qui pose A sur B. Renvoie l'ecart moyen et T."""
    k, R, t = T
    ab = cKDTree(B)
    for _ in range(tours):
        X = k * A @ R.T + t
        (d1, i1), (d2, i2) = ab.query(X, workers=-1), cKDTree(X).query(B, workers=-1)
        P, Q, d = np.concatenate([X, X[i2]]), np.concatenate([B[i1], B]), np.concatenate([d1, d2])
        s = max(np.quantile(d, .9), 1e-6)
        w = (d <= s) / (1 + (d / (.5 * s)) ** 2)
        mp, mq = (P * w[:, None]).sum(0) / w.sum(), (Q * w[:, None]).sum(0) / w.sum()
        X, Y = P - mp, Q - mq
        U, S, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
        e = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
        Rn = U @ np.diag(e) @ Vt
        kn = (S * e).sum() / ((X ** 2).sum(1) * w).sum()
        k, R, t = k * kn, Rn @ R, kn * Rn @ t + mq - kn * Rn @ mp
    X = k * A @ R.T + t
    d = [np.sort(z)[:int(len(z) * .95)].mean() for z in (ab.query(X, workers=-1)[0], cKDTree(X).query(B, workers=-1)[0])]
    return sum(d) / 2, (k, R, t)


def pose(A, B, n=1500, fin=6000):
    """Similitude (k, R, t) qui met la forme A (penchee comme sur la photo) dans la pose de B (droite, de face) : k * A @ R.T + t.
    Renvoie l'ecart moyen (en part de la taille de B) et la similitude."""
    g = np.random.default_rng(0)
    pris = lambda Z, m: Z[g.choice(len(Z), min(m, len(Z)), replace=False)]
    a, b, r = pris(A, n), pris(B, n), []
    for lacet in (-50, -25, 0, 25, 50):
        for bascule in (-25, 0, 25):
            R = rotation(lacet, bascule)
            X = a @ R.T
            k = np.ptp(b, 0).max() / np.ptp(X, 0).max()
            r.append(_icp(a, b, (k, R, (b.max(0) + b.min(0)) / 2 - k * (X.max(0) + X.min(0)) / 2), 14))
    r.sort(key=lambda z: z[0])
    a, b = pris(A, fin), pris(B, fin)
    ecart, T = min((_icp(a, b, T, 25) for _, T in r[:3]), key=lambda z: z[0])
    return ecart / np.ptp(B, 0).max(), T


def superpose(A, B):
    """Comme pose, mais seulement l'ecart et la rotation."""
    ecart, (_, R, _) = pose(A, B)
    return ecart, R


def allongement(P):
    """Profondeur de l'objet comparee a sa largeur et a sa hauteur (sans les 1,5 % de points extremes)."""
    t = np.quantile(P, .985, axis=0) - np.quantile(P, .015, axis=0)
    return t[1] / math.sqrt(t[0] * t[2])


def desaccord(P, ref, R, n=3000):
    """Ecarts entre un modele et la forme de reference, que R amene dans la meme pose : (distance moyenne entre les surfaces,
    en part de la taille ; difference d'allongement)."""
    g = np.random.default_rng(0)
    a, b = (Z[g.choice(len(Z), min(n, len(Z)), replace=False)] for Z in (P, ref))
    X = a @ R.T
    k = np.ptp(b, 0).max() / np.ptp(X, 0).max()
    distance = _icp(a, b, (k, R, (b.max(0) + b.min(0)) / 2 - k * (X.max(0) + X.min(0)) / 2), 12)[0] / np.ptp(ref, 0).max()
    return distance, abs(math.log(allongement(P) / allongement(ref @ R)))


# ---------------------------------------------------------------- profondeur

def etire(P, cam, pente, milieu):
    """Etire (pente > 1) ou tasse la profondeur le long des rayons de l'appareil : vu de la photo, rien ne bouge."""
    c = np.array(cam["c2w"])
    q = (P - c[:3, 3]) @ c[:3, :3]
    d = np.maximum(-q[:, 2], 1e-3)
    return q * (np.exp(milieu + pente * (np.log(d) - milieu)) / d)[:, None] @ c[:3, :3].T + c[:3, 3]


def pente_profondeur(P, z, z_photo, ref, R):
    """De combien etirer la profondeur d'un modele fait d'une seule image (elle ne se voit pas de face).
    Deux avis independants : la profondeur estimee sur la photo par MoGe (z_photo, contre z, celle du modele) et les proportions
    de la forme de reference, tournee dans le repere de la photo par R. On ne corrige que s'ils sont d'accord sur le sens, et du
    plus petit des deux ecarts, 10 % au plus : sur 5 objets connus, chaque avis seul degradait parfois le modele.
    Renvoie (pente, milieu, avis de MoGe, avis de la reference)."""
    x, y = np.log(z), np.log(z_photo)
    w = np.ones(len(x))
    for _ in range(12):  # droite ajustee en ignorant les points aberrants
        mx, my = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
        a = (w * (x - mx) * (y - my)).sum() / max((w * (x - mx) ** 2).sum(), 1e-12)
        e = np.abs(y - my - a * (x - mx))
        w = 1 / (1 + (e / (1.5 * np.median(e) + 1e-4)) ** 2)
    b = allongement(ref @ R) / allongement(P)
    a, b = float(np.clip(a, .5, 2)), float(np.clip(b, .5, 2))
    if (a - 1) * (b - 1) <= 0:
        return 1., mx, a, b
    k = min(abs(math.log(a)), abs(math.log(b)), .10)  # plus fort, une correction uniforme aplatit les parties deja justes
    return math.exp(k if a > 1 else -k), mx, a, b


# ---------------------------------------------------------------- pose droite

def _symetrie(P, dense, tours=40):
    """Plan de symetrie gauche-droite de l'objet, cherche autour de l'axe X : (ecart, normale, angle avec l'axe X)."""
    arbre, r = cKDTree(dense), []
    for lacet in (-36, -24, -12, 0, 12, 24, 36):
        n = np.array([math.cos(math.radians(lacet)), math.sin(math.radians(lacet)), 0.])
        d = float(np.median(P @ n))
        for _ in range(tours):
            M = P - 2 * (P @ n - d)[:, None] * n
            e, i = arbre.query(M, workers=-1)
            w = (e <= np.quantile(e, .85)).astype(float)
            m, q = P - dense[i], (P + dense[i]) / 2  # un point et son image : leur difference donne la normale, leur milieu est sur le plan
            v = np.linalg.eigh((m * w[:, None]).T @ m)[1][:, 2]
            n2 = v * np.sign(v @ n)
            d2 = float(((q @ n2) * w).sum() / w.sum())
            fini = abs(n2 @ n) > 1 - 1e-9 and abs(d2 - d) < 1e-6
            n, d = n2, d2
            if fini:
                break
        e = np.sort(arbre.query(P - 2 * (P @ n - d)[:, None] * n, workers=-1)[0])[:int(len(P) * .9)].mean()
        r.append((e, n, math.degrees(math.acos(min(1., abs(n[0]))))))
    return min(r, key=lambda z: z[0] + 5e-5 * z[2])  # a symetrie egale, le plan le plus proche de l'axe attendu


def debout(P, mini=-40, maxi=15):
    """Bascule (degres) qui pose l'objet a plat, sans forme de reference : une photo prise d'un peu haut donne un objet penche vers
    l'appareil. Bien pose, il touche le sol en plusieurs endroits eloignes. Renvoie (bascule, note) ; bascule 0 si rien n'est net."""
    notes, L = [], np.arange(mini, maxi + .1, .5)
    for b in L:
        X = P @ rotation(0, b).T
        h, l, p = np.ptp(X[:, 2]), np.ptp(X[:, 0]), np.ptp(X[:, 1])
        bas = X[X[:, 2] < X[:, 2].min() + .015 * h]
        cases = len(np.unique(np.floor(bas[:, :2] / (max(l, p) / 40)).astype(int), axis=0))
        notes.append((np.ptp(bas[:, 0]) / l * np.ptp(bas[:, 1]) / p, cases))
    notes = np.array(notes)
    note = notes[:, 0] + .3 * notes[:, 1] / notes[:, 1].max()
    i = int(np.argmax(note))
    net = notes[i, 0] > .2 and 0 < i < len(L) - 1
    return (float(L[i]) if net else 0.), float(notes[i, 0])


def redresse(A, R, n=4000, lacet=15):
    """Affine la pose : symetrie gauche-droite (lacet, roulis), puis appuis au sol (bascule). Garde R quand l'objet n'en a pas."""
    g = np.random.default_rng(0)
    P = A @ R.T
    taille, fait = np.ptp(P, 0).max(), []
    ecart, plan, angle = _symetrie(P[g.choice(len(A), min(n, len(A)), replace=False)], P)
    if ecart < .012 * taille and angle < lacet and abs(plan[2]) < .25:
        x = plan
        y = np.array([0., 1, 0]) - x[1] * x
        y /= np.linalg.norm(y)
        Q = np.stack([x, y, np.cross(x, y)])
        R = Q @ R
        fait.append(f"symetrie {angle:.0f} deg (ecart {ecart / taille:.4f})")
    P = A @ R.T
    mieux = (0., 0.)
    for b in np.arange(-7, 7.1, .5):
        X = P @ rotation(0, b).T
        appui = X[X[:, 2] < X[:, 2].min() + .012 * taille]
        long = np.quantile(appui[:, 1], .97) - np.quantile(appui[:, 1], .03)
        mieux = max(mieux, (long / np.ptp(X[:, 1]) - .01 * abs(b), b))
    if mieux[0] > .45 and abs(mieux[1]) < 6.5:  # au bord de la recherche : indice douteux, on n'y touche pas
        R = rotation(0, mieux[1]) @ R
        fait.append(f"appuis {mieux[1]:.1f} deg")
    return R, ", ".join(fait) or f"aucun indice (symetrie {ecart / taille:.4f})"
