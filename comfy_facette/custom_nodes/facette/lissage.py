"""Efface les facettes parasites (faible angle, etendues) d'un maillage en gardant rivets, trous et aretes.
1. normales tres lissees -> ecart avec les normales d'origine : grand ecart = vrai detail, protege
2. lissage des normales limite aux zones sans detail   3. sommets deplaces pour suivre ces normales"""
import math
import torch


def _normales(v, f):
    n = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)
    a = n.norm(dim=1, keepdim=True)
    return n / a.clamp(min=1e-20), a * .5


def _voisines(f):
    """Paires de faces partageant une arete."""
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(1).values
    cle = e[:, 0] * (int(f.max()) + 1) + e[:, 1]
    cle, ordre = cle.sort()
    face = torch.arange(f.shape[0], device=f.device).repeat(3)[ordre]
    pareil = (cle[1:] == cle[:-1]).nonzero()[:, 0]
    return face[pareil], face[pareil + 1]


def _diffuse(n, a, i, j, poids, tours):
    pi, pj = (poids * a[j]), (poids * a[i])
    for _ in range(tours):
        s = n * a
        s = s.index_add(0, i, n[j] * pi).index_add_(0, j, n[i] * pj)
        n = s / s.norm(dim=1, keepdim=True).clamp(min=1e-20)
    return n


@torch.no_grad()
def lisse(v, f, sigma=.012, bas=7., haut=14., journal=print):
    v = v.float().clone(); f = f.long(); n0, a = _normales(v, f); i, j = _voisines(f); c = v[f].mean(1)
    pas2 = float(((c[i] - c[j]) ** 2).sum(1).median()); tours = int(min(900, max(20, sigma ** 2 / (.75 * pas2 / 3)))); un = torch.ones(i.shape[0], 1, device=v.device)
    ecart = torch.rad2deg(torch.arccos((_diffuse(n0, a, i, j, un, tours) * n0).sum(1).clamp(-1, 1)))
    t = ((ecart - bas) / (haut - bas)).clamp(0, 1); detail = t * t * (3 - 2 * t)
    for _ in range(max(2, int(.0035 / math.sqrt(pas2)))):  # deborde un peu autour des details
        detail = detail.index_reduce(0, i, detail[j], "amax").index_reduce_(0, j, detail[i], "amax")
    for _ in range(4):
        m = torch.zeros_like(detail).index_add_(0, i, detail[j]).index_add_(0, j, detail[i]); k = torch.zeros_like(detail).index_add_(0, i, un[:, 0]).index_add_(0, j, un[:, 0]); detail = .5 * detail + .5 * m / k.clamp(min=1)
    libre = (1 - detail)[:, None]; cible = _diffuse(n0, a, i, j, (libre[i] * libre[j]), tours); cible = cible * libre + n0 * (1 - libre); cible = cible / cible.norm(dim=1, keepdim=True).clamp(min=1e-20)
    nb = torch.zeros(v.shape[0], 1, device=v.device).index_add_(0, f.reshape(-1), torch.ones(f.numel(), 1, device=v.device)).clamp(min=1); v0 = v.clone()
    for _ in range(min(600, tours * 2)):
        d = torch.zeros_like(v)
        p = v[f]; g = p.sum(1, keepdim=True) - 3 * p  # somme des (vj - vi) sur les deux aretes de chaque coin
        d.index_add_(0, f.reshape(-1), (cible[:, None] * (g * cible[:, None]).sum(2, keepdim=True)).reshape(-1, 3)); v = v + d / (3 * nb)
    dep = (v - v0).norm(dim=1); journal(f"[lissage] {f.shape[0]} faces, {tours} tours, zones protegees {float((detail > .5).float().mean()):.0%}, deplacement median {float(dep.median()):.5f}, max {float(dep.max()):.4f}"); return v, detail
