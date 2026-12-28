"""
Prepare un modele GLB pour l'impression 3D : un fichier STL en millimetres, etanche, d'un seul bloc, debout sur une base plate.

Un modele fait pour l'ecran est une peau percee de fentes, sans epaisseur garantie : un logiciel d'impression ne sait pas ce qui est plein.
  1. une peau etanche est tendue autour du modele (alpha wrap de CGAL, livre avec pymeshlab) : l'interieur devient plein ;
  2. les parois plus fines que ce que l'imprimante sait faire sont epaissies ;
  3. le dessous est aplati pour tenir sur le plateau ;
  4. le resultat est controle, et ce qui ne va pas est dit.
Le modele d'origine n'est pas modifie. Le STL ne contient pas de couleurs.

    python impression.py modele.glb piece.stl [hauteur en mm] [filament|resine]
"""
import sys

import numpy as np
import pymeshlab
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from langue import tr

PAROI = {"filament": .8, "resine": .5}  # epaisseur minimale en mm : deux passages d'une buse de 0,4 ; tenue de la resine
FINESSE = .005   # plus petit detail garde, en part de la plus grande dimension
MIETTE = .002    # un morceau detache plus petit que cette part du volume est retire
PLAT = .006      # tranche du bas aplatie, en part de la hauteur


def bouche(p, f, large):
    """Ferme les trous moins larges que `large` : sinon la peau y entre, et la piece devient une coquille creuse.
    Au-dela, c'est le tour d'une feuille ouverte (cape, drapeau), qui doit rester une feuille."""
    p, qui = np.unique(np.round(p, 5), axis=0, return_inverse=True)
    f = qui.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    a, n = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)
    a = a[n == 1]
    if not len(a):
        return p, f, 0
    trou = connected_components(coo_matrix((np.ones(len(a)), a.T), shape=(len(p),) * 2), directed=False)[1][a[:, 0]]
    noms, trou = np.unique(trou, return_inverse=True)
    bas, haut = np.full((len(noms), 3), np.inf), np.full((len(noms), 3), -np.inf)
    np.minimum.at(bas, trou, p[a].min(1))
    np.maximum.at(haut, trou, p[a].max(1))
    ferme = (haut - bas).max(1) < large
    milieu = np.stack([np.bincount(trou, p[a].mean(1)[:, k]) for k in range(3)], 1) / np.bincount(trou)[:, None]
    k = ferme[trou]
    return np.concatenate([p, milieu]), np.concatenate([f, np.c_[a[k], len(p) + trou[k]]]), int(ferme.sum())


def emballe(p, f, finesse):
    """Peau etanche autour du maillage, meme troue ; les fentes plus fines que `finesse` sont fermees."""
    ms, diagonale = pymeshlab.MeshSet(), np.linalg.norm(np.ptp(p, axis=0))
    # triangles donnes un par un : s'ils partagent leurs sommets, un seul triangle a l'envers suffit a rendre la piece creuse
    ms.add_mesh(pymeshlab.Mesh(p[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3)))
    ms.generate_alpha_wrap(alpha=pymeshlab.PercentageValue(100 * finesse / diagonale),
                           offset=pymeshlab.PercentageValue(100 * .08 * finesse / diagonale))
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=False)


def epaisseur(m, maxi, pas=12):
    """Matiere sous chaque sommet, mesuree droit vers l'interieur ; au-dela de `maxi`, la mesure s'arrete."""
    points, k = trimesh.sample.sample_surface(m, 600_000, seed=0)
    arbre, sens = cKDTree(points), m.face_normals[k]
    e, reste = np.full(len(m.vertices), maxi), np.arange(len(m.vertices))
    for t in np.linspace(maxi / pas, maxi, pas):
        x = m.vertices[reste] - t * m.vertex_normals[reste]
        i = arbre.query(x, workers=8)[1]
        dehors = ((x - points[i]) * sens[i]).sum(1) > 0
        e[reste[dehors]] = t - maxi / pas / 2
        reste = reste[~dehors]
    return e


def epaissit(m, paroi):
    """Pousse vers l'exterieur les deux faces des parois trop fines."""
    manque = np.maximum(paroi - epaisseur(m, 1.5 * paroi), 0) / 2
    if not (manque > .02 * paroi).any():
        return m
    a, b = m.edges_unique.T
    n = np.bincount(np.r_[a, b], minlength=len(m.vertices)).clip(1)
    for _ in range(3):  # passage doux entre ce qui est epaissi et le reste, sans rien retirer a ce qui manque
        manque = np.maximum(manque, np.bincount(np.r_[a, b], np.r_[manque[b], manque[a]], len(m.vertices)) / n)
    return trimesh.Trimesh(m.vertices + manque[:, None] * m.vertex_normals, m.faces, process=False)


def principal(m):
    """Sans les miettes detachees ; renvoie aussi le nombre de morceaux restants."""
    morceaux = m.split(only_watertight=False)
    if len(morceaux) < 2:
        return m, len(morceaux)
    volume = np.array([abs(x.volume) for x in morceaux])
    garde = [x for x, v in zip(morceaux, volume) if v > MIETTE * volume.sum()]
    return trimesh.util.concatenate(garde), len(garde)


def prepare(entree, sortie, hauteur=100., machine="filament", suivi=lambda part, texte: None):
    """Ecrit le STL et renvoie les mesures. hauteur : en mm."""
    paroi = PAROI[machine]
    m = trimesh.load(entree, force="mesh", process=False)
    m.remove_unreferenced_vertices()  # un point sans triangle fausserait la taille
    p = np.stack([m.vertices[:, 0], -m.vertices[:, 2], m.vertices[:, 1]], 1)  # GLB : Y en haut ; imprimante : Z en haut
    p = (p - p.min(0)) * hauteur / np.ptp(p[:, 2])
    grand = np.ptp(p, axis=0).max()
    finesse = FINESSE * grand
    p, f, trous = bouche(p, np.asarray(m.faces), .75 * grand)
    suivi(.1, tr("Peau etanche autour du modele", "Watertight skin around the model"))
    m = emballe(p, f, finesse)
    suivi(.5, tr("Epaisseur des parois", "Thickness of the walls"))
    avant = epaisseur(m, 1.5 * paroi)
    epais = epaissit(m, paroi)
    if epais is not m:  # les faces poussees ont pu se croiser : une nouvelle peau remet tout au propre
        suivi(.6, tr("Parois trop fines epaissies", "Thickening the thin walls"))
        m = emballe(epais.vertices, epais.faces, finesse)
    m, morceaux = principal(m)
    bas = m.vertices[:, 2].min()
    z = np.maximum(m.vertices[:, 2] - bas - PLAT * hauteur, 0)
    v = np.c_[m.vertices[:, :2] - m.bounds[:, :2].mean(0), z] * hauteur / z.max()
    m = trimesh.Trimesh(v, m.faces, process=False)
    suivi(.9, tr("Controle", "Checking"))
    m.export(sortie)
    relu = trimesh.load(sortie)  # on controle le fichier ecrit, pas celui en memoire
    apres = epaisseur(m, 1.5 * paroi)
    n, aire, haut = m.face_normals, m.area_faces, m.triangles[:, :, 2].min(1)
    fin = lambda e: float((e < .75 * paroi).mean())
    return {"etanche": bool(relu.is_watertight and relu.is_winding_consistent and relu.volume > 0), "morceaux": morceaux, "trous": trous,
            "dimensions": [round(float(x), 1) for x in relu.extents], "volume_cm3": round(float(relu.volume) / 1000, 1),
            "triangles": len(relu.faces), "paroi": paroi, "trop_fin_avant": round(fin(avant), 4), "trop_fin": round(fin(apres), 4),
            "base_cm2": round(float(aire[(haut < .01) & (n[:, 2] < -.99)].sum()) / 100, 2),
            "porte_a_faux": round(float(aire[(n[:, 2] < -.71) & (haut > .3)].sum() / aire.sum()), 3)}


def texte(r):
    """Le bilan, en phrases."""
    x, y, z = r["dimensions"]
    L = [tr(f"Piece de {x:g} x {y:g} x {z:g} mm, {r['volume_cm3']:g} cm3 si elle est pleine",
            f"Part of {x:g} x {y:g} x {z:g} mm, {r['volume_cm3']:g} cm3 if solid")]
    L.append(tr("Etanche : oui", "Watertight: yes") if r["etanche"] else
             tr("[!] Pas etanche : le logiciel d'impression devra la reparer", "[!] Not watertight: the printing software will have to repair it"))
    if r["trop_fin_avant"] > .5:
        L.append(tr("[!] Le modele est creux ou fait de feuilles fines : regarde l'interieur dans le logiciel d'impression",
                    "[!] The model is hollow or made of thin sheets: look inside it in the printing software"))
    if r["morceaux"] > 1:
        L.append(tr(f"[!] {r['morceaux']} morceaux detaches : ils s'imprimeront separement", f"[!] {r['morceaux']} loose pieces: they will print separately"))
    L.append(tr(f"Parois de moins de {r['paroi']:g} mm : {r['trop_fin_avant']:.1%} avant, {r['trop_fin']:.1%} apres epaississement",
                f"Walls under {r['paroi']:g} mm: {r['trop_fin_avant']:.1%} before, {r['trop_fin']:.1%} after thickening"))
    if r["trop_fin"] > .02:
        L.append(tr("[!] Des parties restent fragiles : imprime plus grand, ou en resine", "[!] Some parts are still fragile: print it larger, or in resin"))
    L.append(tr("Appui sur le plateau :", "Contact with the plate:") + f" {r['base_cm2']:g} cm2"
             + (tr(" [!] peu d'appui : ajoute une bordure (brim)", " [!] very little contact: add a brim") if r["base_cm2"] < 1 else ""))
    if r["porte_a_faux"] > .02:
        L.append(tr(f"Active les supports : {r['porte_a_faux']:.0%} de la surface est en surplomb",
                    f"Turn supports on: {r['porte_a_faux']:.0%} of the surface overhangs"))
    return "\n".join(L)


if __name__ == "__main__":
    print(texte(prepare(sys.argv[1], sys.argv[2], *([float(sys.argv[3])] if len(sys.argv) > 3 else []), *sys.argv[4:5])))
