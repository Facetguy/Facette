"""Langue de Photofacette : francais ou anglais. Dans l'ordre : la variable PHOTOFACETTE_LANGUE (fr ou en), le fichier langue.txt a cote de ce
script (ecrit par l'installateur), sinon la langue de Windows. Tout ce qui n'est pas du francais donne l'anglais."""
import ctypes
import os


def _choisie():
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "langue.txt"), encoding="utf-8-sig") as f:
            fichier = f.read()
    except (OSError, UnicodeDecodeError):
        fichier = ""
    for voulue in (os.environ.get("PHOTOFACETTE_LANGUE", ""), fichier):
        if voulue.strip().lower()[:2] in ("fr", "en"):
            return voulue.strip().lower()[:2]
    try:
        return "fr" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x0C else "en"
    except AttributeError:  # pas sous Windows
        return "en"


LANGUE = _choisie()


def tr(francais, anglais):
    return francais if LANGUE == "fr" else anglais
