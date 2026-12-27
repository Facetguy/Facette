"""Dessine le logo de Facette : un F fait de triangles, comme un maillage 3D. Ecrit logo.svg (icone), marque.svg (F seul) et petit.svg
(moins de triangles, pour 16 a 32 pixels). Puis : python logo.py --icone dossier_des_png  pour assembler facette.ico."""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
ENCRE, CREME, MIMOSA, OCRE, BRUN = "#101B33", "#FFF0B8", "#FFC72E", "#EE9B00", "#A86400"
F = [("128 92 272 92 224 180", CREME), ("272 92 344 180 224 180", OCRE), ("272 92 408 92 344 180", MIMOSA),   # bras du haut
     ("128 92 224 180 128 244", MIMOSA), ("224 180 224 324 128 244", OCRE), ("128 244 224 324 128 428", BRUN), ("224 324 224 372 128 428", MIMOSA),  # montant
     ("224 222 348 222 224 308", CREME), ("348 222 298 308 224 308", OCRE)]  # bras du milieu
PETIT = [("112 80 420 80 340 184 216 184", CREME), ("112 80 216 184 216 384 112 440", MIMOSA), ("216 232 356 232 300 328 216 328", OCRE)]


def triangles(formes, dx=0):
    r = ""
    for pts, c in formes:
        n = [float(x) for x in pts.split()]
        d = "M" + "L".join(f"{n[i] + dx:g} {n[i + 1]:g}" for i in range(0, len(n), 2)) + "Z"
        r += f'<path d="{d}" fill="{c}" stroke="{c}" stroke-width="1.5" stroke-linejoin="round"/>'  # le filet cache les joints
    return r


def ecrit(nom, cadre, corps):
    with open(os.path.join(ICI, nom), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{cadre}" role="img" aria-label="Facette">{corps}</svg>\n')


if __name__ == "__main__":
    if "--icone" in sys.argv:
        from PIL import Image
        d = sys.argv[sys.argv.index("--icone") + 1]
        tailles = (16, 20, 24, 32, 40, 48, 64, 128, 256)
        images = [Image.open(os.path.join(d, f"{t}.png")).convert("RGBA") for t in tailles]
        images[-1].save(os.path.join(ICI, "facette.ico"), sizes=[(t, t) for t in tailles], append_images=images[:-1])
    else:
        tuile = f'<rect width="512" height="512" rx="112" fill="{ENCRE}"/>'
        ecrit("logo.svg", "0 0 512 512", tuile + triangles(F, -6))
        ecrit("petit.svg", "0 0 512 512", tuile.replace("112", "96") + triangles(PETIT, -4))
        ecrit("marque.svg", "124 88 288 344", triangles(F))
