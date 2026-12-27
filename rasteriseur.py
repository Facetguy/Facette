"""
Projection d'un maillage sur une grille de pixels, en PyTorch seul : quel triangle voit-on dans chaque pixel, et a quel endroit du triangle.

Convention : une coordonnee ecran de -1 tombe au centre du premier pixel, +1 au centre du dernier (comme align_corners=True).
Chaque triangle est ramene au repere (0,0) (1,0) (0,1) par une matrice 2x2 ; un pixel est dedans si ses trois poids sont positifs.
Les noms et les arguments de rasterize et interpolate sont ceux que le code de texture appelle.
"""
import torch

PAQUET = 6_000_000  # couples (triangle, pixel) examines a la fois : borne la memoire de la carte graphique


def _coins(sommets, triangles, hauteur, largeur):
    """Coins des triangles en pixels, profondeur (-1 = devant) et 1/w, pour chaque triangle."""
    inverse_w = 1 / sommets[:, 3]
    ecran = sommets[:, :3] * inverse_w[:, None]
    pixels = (ecran[:, :2] + 1) / 2 * torch.tensor([largeur - 1, hauteur - 1], dtype=ecran.dtype, device=ecran.device)
    return pixels[triangles], ecran[:, 2][triangles], inverse_w[triangles]


def _reperes(coins):
    """Pour chaque triangle : la matrice qui donne les poids des coins 1 et 2 a partir de (pixel - coin 0), et s'il a une surface."""
    u, v = coins[:, 1] - coins[:, 0], coins[:, 2] - coins[:, 0]
    surface = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    plein = torch.isfinite(surface) & (surface != 0)
    k = 1 / torch.where(plein, surface, torch.ones_like(surface))
    return torch.stack((torch.stack((v[:, 1], -v[:, 0]), 1), torch.stack((-u[:, 1], u[:, 0]), 1)), 1) * k[:, None, None], plein


def _poids(reperes, coins, choix, points):
    deux = torch.einsum("nij,nj->ni", reperes[choix], points - coins[choix, 0])
    return torch.cat((1 - deux.sum(1, keepdim=True), deux), 1)


def rasterize(pos, tri, resolution):
    """pos [1, N, 4] : sommets en coordonnees homogenes ; tri [F, 3] ; resolution (hauteur, largeur).
    Renvoie (numeros, poids) : numero du triangle visible + 1, ou 0 ; et ses trois poids, perspective comprise."""
    hauteur, largeur = (int(n) for n in resolution)
    triangles = tri.long()
    coins, profondeurs, inverse_w = _coins(pos[0].float(), triangles, hauteur, largeur)
    reperes, plein = _reperes(coins)
    limite = torch.tensor([largeur - 1, hauteur - 1], device=pos.device)
    propre = torch.nan_to_num(coins, nan=-9., posinf=-9., neginf=-9.).clamp(-9, max(hauteur, largeur) + 9.)
    debut = propre.amin(1).ceil().long().clamp(min=0)
    taille = (torch.minimum(propre.amax(1).floor().long(), limite) - debut + 1).clamp(min=0) * plein[:, None]
    nombre = taille.prod(1)

    pres = torch.full((hauteur * largeur,), torch.inf, device=pos.device)       # profondeur la plus proche, par pixel
    aucun = len(triangles)
    vu = torch.full((hauteur * largeur,), aucun, dtype=torch.long, device=pos.device)
    a_voir = nombre.nonzero()[:, 0]
    for lot in _lots(a_voir, nombre[a_voir]):
        n = nombre[lot]
        qui = lot.repeat_interleave(n)
        rang = torch.arange(len(qui), device=pos.device) - (n.cumsum(0) - n).repeat_interleave(n)
        point = debut[qui] + torch.stack((rang % taille[qui, 0], rang // taille[qui, 0]), 1)
        p = _poids(reperes, coins, qui, point.float())
        z = (p * profondeurs[qui]).sum(1)
        garde = (p.amin(1) >= 0) & (z >= -1)
        qui, z, case = qui[garde], z[garde], (point[:, 1] * largeur + point[:, 0])[garde]
        avant = pres.clone()
        pres.scatter_reduce_(0, case, z, "amin")
        vu[pres < avant] = aucun                       # un triangle plus proche est arrive : l'ancien ne compte plus
        devant = z == pres[case]
        vu.scatter_reduce_(0, case[devant], qui[devant], "amin")   # a egalite, le premier triangle

    touche = (vu < aucun).nonzero()[:, 0]
    poids = torch.zeros((hauteur * largeur, 3), device=pos.device)
    if len(touche):
        qui = vu[touche]
        p = _poids(reperes, coins, qui, torch.stack((touche % largeur, touche // largeur), 1).float()) * inverse_w[qui]
        poids[touche] = p / p.sum(1, keepdim=True)
    numeros = torch.where(vu < aucun, vu + 1, torch.zeros_like(vu)).int()
    return numeros.view(hauteur, largeur), poids.view(hauteur, largeur, 3)


def _lots(triangles, nombre):
    """Coupe la liste de triangles en paquets d'environ PAQUET pixels."""
    if not len(triangles):
        return []
    numero = (nombre.cumsum(0) - 1) // PAQUET
    return torch.split(triangles, torch.unique_consecutive(numero, return_counts=True)[1].tolist())


def interpolate(col, findices, barycentric, tri):
    """Valeurs par sommet (col [1, N, C]) etalees sur l'image ; zero la ou il n'y a rien."""
    dedans = findices > 0
    image = torch.zeros((*findices.shape, col.shape[-1]), dtype=col.dtype, device=col.device)
    sommets = tri.long()[findices[dedans].long() - 1]
    image[dedans] = torch.einsum("pk,pkc->pc", barycentric[dedans].to(col.dtype), col[0][sommets])
    return image[None]
