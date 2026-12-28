"""Dessine le logo de Photofacette : un P en facettes, comme un maillage 3D, dont la boucle est l'ouverture d'un objectif photo.
    python logo.py    (Python 3 et Pillow)
Ecrit logo.svg et logo.png (icone), marque.svg (P seul), petit.svg (moins de facettes, pour 16 a 32 pixels) et photofacette.ico."""
import math
import os

from PIL import Image, ImageDraw

ICI = os.path.dirname(os.path.abspath(__file__))
ENCRE, CREME, MIMOSA, OCRE, BRUN = "#101B33", "#FFF0B8", "#FFC72E", "#EE9B00", "#A86400"
# les six lames de l'objectif, dans l'ordre des aiguilles depuis midi : facette du dehors, facette du dedans
LAMES = [(MIMOSA, CREME), (OCRE, MIMOSA), (BRUN, OCRE), (OCRE, BRUN), (MIMOSA, OCRE), (CREME, MIMOSA)]


def hexagone(cx, cy, r, tourne=0):
    return [(cx + r * math.cos(math.radians(tourne - 90 + 60 * i)), cy + r * math.sin(math.radians(tourne - 90 + 60 * i))) for i in range(6)]


def lettre(cx, cy, r, ouverture, tourne, large, bas, petit=False):
    """Formes (points, couleur) du P : la boucle, le coin du haut et le pied."""
    dehors, dedans = hexagone(cx, cy, r), hexagone(cx, cy, r * ouverture, tourne)
    formes = []
    for i, (c1, c2) in enumerate(LAMES):
        j = (i + 1) % 6
        if petit:
            formes.append(([dehors[i], dehors[j], dedans[j], dedans[i]], c1))
        else:
            formes += [([dehors[i], dehors[j], dedans[i]], c1), ([dehors[j], dedans[j], dedans[i]], c2)]
    haut, gauche = dehors[0], dehors[4]
    x = gauche[0]
    pli = (x + large, gauche[1] + large * math.tan(math.radians(30)))  # la ou le pied quitte la boucle
    formes.append(([(x, haut[1]), haut, dehors[5]], CREME))
    if petit:
        return formes + [([gauche, pli, (x + large, bas - .74 * large), (x, bas)], MIMOSA)]
    return formes + [([gauche, pli, (x, bas)], MIMOSA), ([pli, (x + large, bas - .74 * large), (x, bas)], BRUN)]


GRAND = lettre(264, 210, 148, .5, 45, 86, 444)
PETIT = lettre(262, 216, 168, .46, 30, 104, 462, petit=True)


def svg(nom, cadre, formes, rayon=None):
    corps = "" if rayon is None else f'<rect width="512" height="512" rx="{rayon}" fill="{ENCRE}"/>'
    for points, c in formes:  # le filet cache les joints
        corps += f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in points)}Z" fill="{c}" stroke="{c}" stroke-width="1.5" stroke-linejoin="round"/>'
    with open(os.path.join(ICI, nom), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{cadre}" role="img" aria-label="Photofacette">{corps}</svg>\n')


def image(formes, taille, rayon):
    n = max(2048 // taille, 4) * taille  # dessine en grand, puis reduit : bords lisses
    im, k = Image.new("RGBA", (n, n)), n / 512
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, n - 1, n - 1), rayon * k, fill=ENCRE)
    for points, c in formes:
        p = [(x * k, y * k) for x, y in points]
        d.polygon(p, fill=c)
        d.line([*p, p[0]], fill=c, width=max(1, round(1.5 * k)))
    return im.resize((taille, taille), Image.LANCZOS)


if __name__ == "__main__":
    svg("logo.svg", "0 0 512 512", GRAND, 112)
    svg("petit.svg", "0 0 512 512", PETIT, 96)
    x, y = [p[0] for f, _ in GRAND for p in f], [p[1] for f, _ in GRAND for p in f]
    svg("marque.svg", f"{min(x) - 4:.0f} {min(y) - 4:.0f} {max(x) - min(x) + 8:.0f} {max(y) - min(y) + 8:.0f}", GRAND)
    image(GRAND, 512, 112).save(os.path.join(ICI, "logo.png"))
    tailles = (16, 20, 24, 32, 40, 48, 64, 128, 256)
    images = [image(PETIT, t, 96) if t <= 32 else image(GRAND, t, 112) for t in tailles]
    images[-1].save(os.path.join(ICI, "photofacette.ico"), sizes=[(t, t) for t in tailles], append_images=images[:-1])
