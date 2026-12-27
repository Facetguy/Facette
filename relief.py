"""
Details et symetrie du modele (mode "Fidelite maximale"), entre le calage sur les images et le report des couleurs.

Relief : MoGe estime, pour chaque pixel d'une image, vers ou la surface est tournee. Ses grandes formes sont moins sures que
celles du modele, mais ses details (cotes, rivets, boucles, plis) sont bien plus nets. On garde donc les grandes formes du
modele, on prend les details de l'image, et la surface est deplacee pour suivre ces orientations.

Symetrie : un personnage est presque toujours symetrique, sauf ce qu'il porte (epee, bouclier, sangle). On cherche le plan de
symetrie puis, point par point, si l'autre cote a vraiment la meme chose au meme endroit : meme surface, meme orientation, meme
couleur. Ces points-la sont equilibres, et ce qu'aucune image ne montre est complete par l'autre cote. Le reste n'est pas touche.
"""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree


RAYON = .045  # plus petit : detail, pris dans les images ; plus grand : forme generale, prise au modele


def rampe(t, a, b):
    """0 a la valeur a, 1 a la valeur b (a > b possible)."""
    return ((t - a) / (b - a)).clamp(0, 1)


def unite(x):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def tourne(a, b, x):
    """Applique a x la plus petite rotation qui amene a sur b (vecteurs de longueur 1)."""
    v, c = torch.linalg.cross(a, b), (a * b).sum(-1, keepdim=True)
    return x * c + torch.linalg.cross(v, x) + v * (v * x).sum(-1, keepdim=True) / (1 + c).clamp(min=.2)


class Surface:
    """Le maillage soude, sur la carte graphique, avec de quoi lisser et resoudre dessus."""

    def __init__(self, pos, tri, dev):
        self.p = torch.as_tensor(pos, dtype=torch.float32, device=dev)
        f = torch.as_tensor(tri, dtype=torch.int64, device=dev)
        self.f = f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        n = len(self.p)
        a = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(1).values
        cle = torch.unique(a[:, 0] * n + a[:, 1])
        self.a, self.b = cle // n, cle % n
        self.degre = torch.bincount(torch.cat([self.a, self.b]), minlength=n).clamp(min=1).float()[:, None]
        self.pas2 = float(((self.p[self.a] - self.p[self.b]) ** 2).sum(1).mean())
        self.taille = float((self.p.amax(0) - self.p.amin(0)).max())

    def triangles(self):
        """Orientation et aire des triangles."""
        t = self.p[self.f]
        n = torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        l = n.norm(dim=1, keepdim=True)
        return n / l.clamp(min=1e-20), l * .5

    def aux_sommets(self, x):
        """Somme aux sommets d'une grandeur connue par triangle."""
        return torch.zeros(len(self.p), x.shape[1], device=x.device).index_add_(0, self.f.reshape(-1), x.repeat_interleave(3, 0))

    def normales(self):
        n, a = self.triangles()
        return unite(self.aux_sommets(n * a))

    def lisse(self, x, rayon):
        """Moyenne sur la surface, a `rayon` pres."""
        for _ in range(max(1, int(rayon ** 2 / (.25 * self.pas2)))):
            s = torch.zeros_like(x).index_add_(0, self.a, x[self.b]).index_add_(0, self.b, x[self.a])
            x = .5 * x + .5 * s / self.degre
        return x

    def tend(self, choix, tours=60):
        """Retend la surface, comme une peau, sur les sommets choisis."""
        for _ in range(tours):
            s = torch.zeros_like(self.p).index_add_(0, self.a, self.p[self.b]).index_add_(0, self.b, self.p[self.a])
            self.p = torch.where(choix[:, None], s / self.degre, self.p)

    def place(self, loin=.04, pas=12):
        """Jusqu'ou chaque sommet peut bouger sans traverser une autre surface : vers l'interieur (epaisseur de matiere) et vers
        l'exterieur (vide devant)."""
        p, n = (z.cpu().numpy() for z in (self.p, self.normales()))
        arbre, r = cKDTree(p), []
        for sens in (-1, 1):
            libre = np.full(len(p), loin * self.taille, np.float32)
            essais = np.geomspace(loin, loin / 60, pas) * self.taille
            for h, avant in zip(essais, [*essais[1:], 0.]):  # du plus loin au plus pres : le dernier obstacle trouve gagne
                q = p + sens * h * n
                j = arbre.query(q, workers=-1)[1]
                dehors = ((q - p[j]) * n[j]).sum(1) * sens < 0  # passe de l'autre cote d'une surface
                # la surface de depart ne compte pas : celle d'en face est tournee a l'oppose
                libre[dehors & ((n[j] * n).sum(1) < .2)] = avant
            r.append(torch.as_tensor(libre, device=self.p.device)[:, None])
        return r

    def retient(self, p0, place, part=.33):
        """Ramene les deplacements depuis p0 dans la place disponible, pour qu'aucune plaque fine ne se traverse."""
        n = self.normales()
        d = ((self.p - p0) * n).sum(1, keepdim=True)
        trop = d - torch.minimum(torch.maximum(d, -part * place[0]), part * place[1])
        self.p = self.p - n * torch.where(trop.abs() > 0, trop, self.lisse(trop, .004 * self.taille))

    def faces_proches(self, loin=.015, voisins=40):
        """Couples de points dos a dos (plaque mince) ou face a face (petit vide) : numeros i et j, et ecart le long de la normale de i."""
        p, n = (z.cpu().numpy() for z in (self.p, self.normales()))
        loin = loin * self.taille
        d, j = cKDTree(p).query(p, voisins, distance_upper_bound=loin, workers=-1)
        manque = ~np.isfinite(d)
        j[manque] = 0
        v = p[j] - p[:, None]
        h = (v * n[:, None]).sum(-1)
        cote = np.sqrt(np.maximum((v ** 2).sum(-1) - h ** 2, 0))
        oui = ~manque & ((n[j] * n[:, None]).sum(-1) < -.5) & (cote < np.maximum(.7 * np.abs(h), .8 * self.pas2 ** .5))
        i, k = [], []
        for sens in (oui & (h < 0), oui & (h > 0)):  # le plus proche derriere, puis le plus proche devant
            c = np.where(sens, np.abs(h), np.inf)
            m = c.argmin(1)
            l = np.where(np.isfinite(c[np.arange(len(p)), m]))[0]
            i.append(l)
            k.append(m[l])
        i, k = np.concatenate(i), np.concatenate(k)
        return tuple(torch.as_tensor(z, device=self.p.device) for z in (i, j[i, k], h[i, k].astype(np.float32)))

    def demele(self, couples, garde=.5, mince=.0015, tours=60):
        """Apres un deplacement : rend a chaque plaque mince et a chaque petit vide au moins `garde` de son epaisseur de depart,
        et a une plaque au moins `mince` (part de la taille de l'objet) : plus fine que la maille, elle se traverse entre les sommets.
        Sans cela l'envers d'un tissu ou d'une armure ressort par endroits sur l'endroit."""
        i, j, h0 = couples
        s = h0.sign()[:, None]
        voulu = garde * h0.abs()[:, None]
        voulu = torch.where(s < 0, voulu.clamp(min=mince * self.taille), voulu)
        for _ in range(tours):
            n = self.normales()
            axe = unite(n[i] - n[j])
            manque = (voulu - ((self.p[j] - self.p[i]) * axe).sum(1, keepdim=True) * s).clamp(min=0)
            if float((manque > .05 * voulu).float().mean()) < 1e-4:
                break
            v = axe * manque * s * .5
            somme = torch.zeros_like(self.p).index_add_(0, j, v).index_add_(0, i, -v)
            nombre = torch.zeros(len(self.p), 1, device=self.p.device).index_add_(0, j, (manque > 0).float()).index_add_(0, i, (manque > 0).float())
            c = somme / nombre.clamp(min=1)
            self.p = self.p + torch.where(nombre > 0, c, .5 * self.lisse(c, .002 * self.taille))  # le voisinage suit un peu

    def suit(self, but, p0, attache, tours=400):
        """Deplace les sommets pour que chaque triangle prenne l'orientation `but`, en restant pres de p0 a grande echelle
        (`attache` : taille au-dela de laquelle la position compte plus que l'orientation). Moindres carres, gradient conjugue."""
        f, t = self.f, self.p[self.f]
        nor, aire = self.triangles()
        e = torch.stack([t[:, 2] - t[:, 1], t[:, 0] - t[:, 2], t[:, 1] - t[:, 0]], 1)  # arete opposee a chaque sommet
        w = torch.stack([-(e[:, (k + 1) % 3] * e[:, (k + 2) % 3]).sum(1) for k in range(3)], 1) / (4 * aire).clamp(min=1e-12)
        w = w.clamp(.02, 5).reshape(-1, 1)
        g = w * tourne(nor[:, None].expand(-1, 3, -1), but[:, None].expand(-1, 3, -1), e).reshape(-1, 3)
        i, j = f[:, [1, 2, 0]].reshape(-1), f[:, [2, 0, 1]].reshape(-1)
        masse = self.aux_sommets(aire / 3) / attache ** 2

        def produit(z):
            d = w * (z[j] - z[i])
            return (masse * z).index_add_(0, j, d).index_add_(0, i, -d)

        b = (masse * p0).index_add_(0, j, g).index_add_(0, i, -g)
        diag = masse.clone().index_add_(0, i, w).index_add_(0, j, w).clamp(min=1e-12)
        x = self.p.clone()
        r = b - produit(x)
        z = r / diag
        d, rz, fin = z.clone(), (r * z).sum(), 1e-4 * float(b.norm())
        for k in range(tours):
            q = produit(d)
            pas = rz / (d * q).sum().clamp(min=1e-20)
            x += pas * d
            r -= pas * q
            if k % 20 == 0 and float(r.norm()) < fin:
                break
            z = r / diag
            rz, avant = (r * z).sum(), rz
            d = z + rz / avant * d
        return x


# ---------------------------------------------------------------- symetrie

def cherche_plan(s, n=6000, points=60000):
    """Plan de symetrie (normale, distance) cherche autour de l'axe X, et part de la surface qui a son pendant en face."""
    nor, aire = (z.cpu().numpy().astype(np.float64) for z in s.triangles())
    g, r, taille = np.random.default_rng(0), [], s.taille
    k = g.choice(len(aire), points, p=aire[:, 0] / aire.sum())
    P, N = s.p[s.f].mean(1).cpu().numpy().astype(np.float64)[k], nor[k]
    arbre = cKDTree(np.concatenate([P, .05 * taille * N], 1))
    q = g.choice(points, n, replace=False)

    def pendants(a, d):
        M, NM = P[q] - 2 * (P[q] @ a - d)[:, None] * a, N[q] - 2 * (N[q] @ a)[:, None] * a
        j = arbre.query(np.concatenate([M, .05 * taille * NM], 1), workers=-1)[1]
        return j, np.linalg.norm(P[j] - M, axis=1), (N[j] * NM).sum(1)

    for lacet in (-30, -15, 0, 15, 30):
        a = np.array([math.cos(math.radians(lacet)), math.sin(math.radians(lacet)), 0.])
        d = float(np.median(P @ a))
        for tol in np.geomspace(.08, .01, 40) * taille:  # de plus en plus exigeant : ce qui n'a pas de pendant finit par ne plus compter
            j, e, c = pendants(a, d)
            w = np.exp(-(e / tol) ** 2) * (c > .5)
            if w.sum() < 50:
                break
            m, moitie = P[q] - P[j], (P[q] + P[j]) / 2  # un point et son pendant : la difference suit la normale, le milieu est sur le plan
            v = np.linalg.eigh((m * w[:, None]).T @ m)[1][:, 2]
            a = v * np.sign(v @ a)
            d = float(((moitie @ a) * w).sum() / w.sum())
        _, e, c = pendants(a, d)
        r.append((float(((e < .015 * taille) & (c > .7)).mean()), a, d))
    part, a, d = max(r, key=lambda z: z[0] - .002 * math.degrees(math.acos(min(1, abs(z[1][0])))))
    return (a, d), part


class Symetrie:
    """Pour chaque sommet, son pendant de l'autre cote et `force`, la confiance qu'on lui fait (0 : rien de pareil en face)."""

    def __init__(self, s, plan, couleurs):
        """couleurs : couleur generee (en logarithme) de chaque sommet."""
        self.a, self.d = (torch.as_tensor(np.asarray(z), dtype=torch.float32, device=s.p.device) for z in plan)
        self.cale(s)
        t, N = s.taille, s.normales()
        forme = rampe((s.p[self.j] - self.image).norm(dim=1), .03 * t, .015 * t) * rampe((N[self.j] * self.reflet(N)).sum(1), .4, .75)
        teinte = s.lisse(couleurs, .006 * t)
        pareil = (forme * rampe((teinte - teinte[self.j]).abs().amax(1), .7, .35))[:, None]
        # des zones, pas des points isoles : on s'ecarte un peu de ce qui differe, et un ilot dans le bouclier ne compte pas
        self.force = rampe(s.lisse(pareil, .012 * t), .6, .92) * pareil * rampe(s.lisse(pareil, .05 * t), .4, .65)

    def reflet(self, x):
        """Miroir d'une direction."""
        return x - 2 * (x @ self.a)[:, None] * self.a

    def cale(self, s):
        """Retrouve les pendants (a refaire quand la surface a bouge)."""
        P, N = s.p, s.normales()
        self.image = P - 2 * (P @ self.a - self.d)[:, None] * self.a
        X, Y = (torch.cat([p, .03 * s.taille * n], 1).cpu().numpy() for p, n in ((P, N), (self.image, self.reflet(N))))
        self.j = torch.as_tensor(cKDTree(X).query(Y, workers=-1)[1], device=P.device)
        self.ecart = ((P[self.j] - self.image) * N[self.j]).sum(1, keepdim=True)  # entre les deux surfaces, le long de la normale
        self.vers = self.image + self.ecart * N[self.j]  # le point d'en face, pose sur la surface

    def equilibre(self, s):
        """Deplacement qui rend les deux cotes egaux : chacun fait la moitie du chemin."""
        return s.lisse(.5 * self.force * self.ecart * self.reflet(s.normales()[self.j]), .008 * s.taille)


# ---------------------------------------------------------------- relief

def accord(lu, n):
    """L'image parle-t-elle bien de cette face du modele ? Orientations proches."""
    return rampe((lu * n).sum(1), .35, .7)


def tendances(s, lectures, rayon):
    """Pour chaque image, aux sommets : ses grandes formes, celles du modele aux memes endroits, et si l'image dit quelque chose ici.
    lectures : (orientation lue, poids, cosinus) au centre de chaque triangle."""
    n, aire = s.triangles()
    r = []
    for lu, w, _ in lectures:
        w = (w * accord(lu, n))[:, None]
        m = s.lisse(s.aux_sommets(torch.cat([lu * w, n * w, w, torch.ones_like(w)], 1) * aire) * 1e5, rayon)
        r.append(torch.cat([unite(m[:, :3]), unite(m[:, 3:6]), (m[:, 6:7] > .02 * m[:, 7:]).float()], 1))
    return r


def melange(n, lectures, grandes, gain):
    """Orientation voulue (grandes formes du modele, details des images) et confiance de 0 a 1. n : orientation actuelle.
    La tranche d'une ceinture, que l'image ne montre pas, garde son orientation au lieu d'etre confondue avec le dessus."""
    voulu, poids = torch.zeros_like(n), torch.zeros(len(n), 1, device=n.device)
    haut = torch.stack([c for _, _, c in lectures]).amax(0)
    for (lu, w, cos), g in zip(lectures, grandes):
        image, modele = unite(g[:, :3]), unite(g[:, 3:6])
        k = w * accord(lu, n) * rampe(cos / (haut + 1e-6), .45, .8) * g[:, 6]
        voulu += unite(tourne(image, modele, unite(image + gain * (lu - image)))) * k[:, None] ** 4
        poids = torch.maximum(poids, k[:, None])
    c = (poids * 1.6).clamp(0, 1)
    return unite(voulu), c * c * (3 - 2 * c)


def sculpte(s, lit, sym=None, rayon=RAYON, attache=.05, tours=2, gain=1.):
    """Grave dans la surface s les details lus par lit(points, orientations) -> [(orientation, poids, cosinus) par image], et rend
    pareils les deux cotes la ou sym le permet. Renvoie un compte rendu."""
    depart, place, pli = s.p.clone(), s.place(), s.lisse(s.normales(), .01 * s.taille).norm(dim=1, keepdim=True)
    if sym:
        s.p = s.p + sym.equilibre(s)
        s.retient(depart, place)
    repere, sur = s.p.clone(), None
    for _ in range(tours if lit else 0):
        n, aire = s.triangles()
        lectures = lit(s.p[s.f].mean(1), n)
        voulu, c = melange(n, lectures, [g[s.f].mean(1) for g in tendances(s, lectures, rayon)], gain)
        but = unite(voulu * c + n * (1 - c))
        if sym:  # ce qu'aucune image ne montre : les details du cote visible
            sym.cale(s)
            m = s.aux_sommets(torch.cat([voulu * c, c, torch.ones_like(c)], 1) * aire)
            vu = (m[:, 3:4] / m[:, 4:].clamp(min=1e-12))[sym.j]
            face = torch.cat([sym.reflet(unite(m[:, :3])[sym.j]), vu * sym.force], 1)[s.f].mean(1)
            autre = unite(face[:, :3])
            k = (1 - c) * face[:, 3:] * rampe((autre * n).sum(1, keepdim=True), .35, .7)
            but, c = unite(but * (1 - k) + autre * k), torch.maximum(c, k)
        s.p, sur = s.suit(but, repere, attache), c
        s.retient(depart, place)
    # le fil d'une lame : chaque sommet y bouge d'une quantite un peu differente et le bord se couvre de dents. La ou la matiere est
    # mince et la surface repliee sur elle-meme, seul le mouvement d'ensemble est garde
    k = (1 - rampe(s.lisse(torch.minimum(*place), .004 * s.taille), .008 * s.taille, .02 * s.taille)) * (1 - rampe(pli, .6, .85))
    k = s.lisse(k, .004 * s.taille)
    d = s.p - depart
    s.p = depart + d * (1 - k) + s.lisse(d, .012 * s.taille) * k
    d = (s.p - depart).norm(dim=1)
    return (f"{float((sur > .5).float().mean()) if sur is not None else 0:.0%} des triangles sculptes d'apres les images, "
            f"{float((sym.force > .5).float().mean()) if sym else 0:.0%} des points symetriques, "
            f"deplacement median {float(d.median()):.4f}, 95 % < {float(d.quantile(.95)):.4f}, max {float(d.max()):.4f}")
