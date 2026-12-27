"""
Couleurs des zones qu'aucune vue ne montre (interieur des plis, dessous...).

Les couleurs connues sont fixees, puis la couleur se repartit le long des aretes comme de la chaleur : chaque sommet inconnu prend
la moyenne de ses voisins, ponderee par la proximite. C'est un systeme lineaire creux, resolu par gradient conjugue.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg


def _repartit(aretes, longueurs, valeurs, connus):
    """Complete `valeurs` [N, C] aux sommets non `connus`. Renvoie (valeurs, sommets remplis)."""
    n = len(valeurs)
    i, j = np.concatenate((aretes, aretes[:, ::-1])).T
    lien = coo_matrix((np.tile(1 / np.maximum(longueurs, 1e-4), 2), (i, j)), shape=(n, n)).tocsr()
    morceau = connected_components(lien, directed=False)[1]
    colorie = np.zeros(morceau.max() + 1, bool)
    colorie[morceau[connus]] = True                 # un morceau sans aucune couleur connue reste tel quel
    libres = ~connus & colorie[morceau]
    if libres.any():
        vers = lien[libres]
        total = np.asarray(vers.sum(1)).ravel()
        systeme, amorce = diags(total) - vers[:, libres], diags(1 / total)
        depart = valeurs[connus].mean(0)
        for c in range(valeurs.shape[1]):
            cote = vers[:, connus] @ valeurs[connus, c]
            valeurs[libres, c] = cg(systeme, cote, x0=np.full(int(libres.sum()), depart[c]), rtol=1e-4, maxiter=400, M=amorce)[0]
    return valeurs, connus | libres


def meshVerticeInpaint(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx, method="smooth"):
    """Nom et arguments attendus par le code de texture. Renvoie la texture et le masque completes aux sommets."""
    hauteur, largeur = mask.shape[:2]
    coins, uv = pos_idx.ravel(), vtx_uv[uv_idx.ravel()]
    colonne = np.clip(np.rint(uv[:, 0] * (largeur - 1)), 0, largeur - 1).astype(int)
    ligne = np.clip(np.rint((1 - uv[:, 1]) * (hauteur - 1)), 0, hauteur - 1).astype(int)
    peints = mask[ligne, colonne] > 0
    somme, combien = np.zeros((len(vtx_pos), texture.shape[2])), np.bincount(coins[peints], minlength=len(vtx_pos))
    np.add.at(somme, coins[peints], texture[ligne[peints], colonne[peints]])
    connus = combien > 0
    texture, mask = texture.copy(), mask.copy()
    if not connus.any():
        return texture, mask
    aretes = np.unique(np.sort(np.concatenate((pos_idx[:, [0, 1]], pos_idx[:, [1, 2]], pos_idx[:, [2, 0]])), 1), axis=0)
    longueurs = np.linalg.norm(vtx_pos[aretes[:, 0]] - vtx_pos[aretes[:, 1]], axis=1)
    couleurs, remplis = _repartit(aretes, longueurs, somme / np.maximum(combien, 1)[:, None], connus)
    ecrit = ~peints & remplis[coins]
    texture[ligne[ecrit], colonne[ecrit]] = couleurs[coins[ecrit]]
    mask[ligne[ecrit], colonne[ecrit]] = 255
    return texture, mask
