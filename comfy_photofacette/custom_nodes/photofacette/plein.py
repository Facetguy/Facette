"""Remplit l'interieur d'une sculpture creuse. Pixal3D laisse souvent le dessous ou le dos ouvert : l'objet n'est alors qu'une
coquille mince et trouee. On glisse dedans un noyau plein ; entre lui et la coquille il ne reste qu'une fente, que RemeshMesh sait
fermer. Le noyau n'existe que la ou deux formes sont d'accord qu'il y a de la matiere : celle de Hunyuan3D-2, toujours fermee mais
qui garde les vrais creux (tasse, chaussure), et la sculpture elle-meme, emballee pour que ses trous ne comptent pas."""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, label


def matiere(v, f, n, lot=20_000_000):
    """Le cube [-0,5 ; 0,5] decoupe en n x n x n : vrai dans la matiere d'un maillage ferme, c'est-a-dire aux points d'ou, en montant,
    on sort une fois de plus qu'on n'entre. Chaque triangle n'est compare qu'aux colonnes de points qu'il peut couper."""
    dev, pas = v.device, 1.7e-6  # decale : jamais pile sur une arete
    c = (torch.arange(n, device=dev) + .5) / n - .5
    t = v[f]
    lo, hi = t[..., :2].amin(1), t[..., :2].amax(1)
    i0, i1 = (((lo - pas + .5) * n - .5).ceil().clamp(min=0)).long(), (((hi - pas + .5) * n - .5).floor().clamp(max=n - 1)).long()
    cote = (i1 - i0 + 1).clamp(min=0)
    nb = cote[:, 0] * cote[:, 1]
    garde = nb.nonzero()[:, 0]
    marches = torch.zeros(n * n * (n + 1), device=dev)
    fin = nb[garde].cumsum(0)
    for g in garde.split(max(1, int(lot // max(1, float(fin[-1]) / len(garde))))) if len(garde) else ():
        k = torch.repeat_interleave(torch.arange(len(g), device=dev), nb[g])
        rang = torch.arange(len(k), device=dev) - (nb[g].cumsum(0) - nb[g])[k]
        large = cote[g[k], 1]
        x, y = i0[g[k], 0] + rang // large, i0[g[k], 1] + rang % large
        q = torch.stack([c[x], c[y]], 1) + pas
        a, b, d = t[g[k]].unbind(1)
        aire2 = lambda p, r: (r[:, 0] - p[:, 0]) * (q[:, 1] - p[:, 1]) - (r[:, 1] - p[:, 1]) * (q[:, 0] - p[:, 0])
        ab, bc, ca = aire2(a, b), aire2(b, d), aire2(d, a)
        o = ((ab > 0) & (bc > 0) & (ca > 0)) | ((ab < 0) & (bc < 0) & (ca < 0))
        ab, bc, ca = ab[o], bc[o], ca[o]
        aire = ab + bc + ca
        haut = (bc * a[o, 2] + ca * b[o, 2] + ab * d[o, 2]) / aire
        # compte pour tous les points de la colonne situes dessous : rangs 0 a sous - 1
        sous = torch.searchsorted(c, haut)
        marches.index_add_(0, (x[o] * n + y[o]) * (n + 1) + sous, aire.sign())
    m = marches.reshape(n * n, n + 1).flip(1).cumsum(1).flip(1)[:, 1:]
    return (m.abs() > .5).reshape(n, n, n).cpu().numpy()


def surface(champ):
    """Surface lisse ou le champ (n x n x n, negatif au bord) change de signe : (sommets en cases, triangles)."""
    n, dev = champ.shape[0], champ.device
    coins = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    bloc = lambda o: champ[o[0]:n - 1 + o[0], o[1]:n - 1 + o[1], o[2]:n - 1 + o[2]]
    somme, nb = torch.zeros(n - 1, n - 1, n - 1, 3, device=dev), torch.zeros(n - 1, n - 1, n - 1, device=dev)
    for p in coins:
        for axe in range(3):
            if p[axe]:
                continue
            q = tuple(1 if k == axe else p[k] for k in range(3))
            a, b = bloc(p), bloc(q)
            coupe = (a > 0) != (b > 0)
            t = torch.where(coupe, a / torch.where(coupe, a - b, 1.), 0.)
            for k in range(3):
                somme[..., k] += coupe * (t if k == axe else p[k])
            nb += coupe
    actif = nb > 0
    numero = torch.cumsum(actif.reshape(-1), 0).reshape(actif.shape) - 1
    sommets = torch.stack(actif.nonzero(as_tuple=True), 1) + somme[actif] / nb[actif][:, None]
    tri = []
    for axe in range(3):  # autour de chaque arete coupee, les quatre cases voisines forment un carreau
        x = champ.movedim(axe, 0) > 0
        m = numero.movedim(axe, 0)
        i, j, k = (x[:-1, 1:-1, 1:-1] != x[1:, 1:-1, 1:-1]).nonzero(as_tuple=True)
        a, b, c, d = m[i, j, k], m[i, j + 1, k], m[i, j + 1, k + 1], m[i, j, k + 1]
        tri += [torch.stack([a, b, c], 1), torch.stack([a, c, d], 1)]
    return sommets, torch.cat(tri)


def noyau(emballage, reference, n=192, marge=.02, journal=print):
    """Noyau plein, a au moins `marge` sous les deux surfaces (maillages fermes : sommets, faces). None s'il n'y a rien a remplir."""
    profondeur = np.minimum(*(distance_transform_edt(matiere(v, f, n)) / n for v, f in (emballage, reference)))
    champ = gaussian_filter(profondeur - marge, 1.5).astype(np.float32)
    champ[[0, -1]] = champ[:, [0, -1]] = champ[:, :, [0, -1]] = -marge
    morceaux, nb = label(champ > 0)
    if not nb:
        return None
    tailles = np.bincount(morceaux.reshape(-1))[1:]
    petits = np.flatnonzero(tailles < .01 * tailles.max()) + 1
    champ[np.isin(morceaux, petits)] = -1e-4
    s, t = surface(torch.tensor(champ, device=emballage[0].device))
    journal(f"[plein] noyau : {tailles.sum() / n ** 3:.4f} de volume, {nb - len(petits)} morceau(x), {len(t)} faces")
    return (s + .5) / n - .5, t
