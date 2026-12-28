"""Fabrique Photofacette-Setup.exe : Photofacette.exe et tous les fichiers du depot dans une archive, elle-meme dans l'installateur.
    python application/installateur.py          (Python 3 et le compilateur fourni avec Windows, rien d'autre)"""
import os
import subprocess
import sys
import tempfile
import zipfile

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
CSC = os.path.join(os.environ["WINDIR"], "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe")
# ce qui n'est pas du code de Photofacette (voir .gitignore)
SAUF = {".git", "Hunyuan3D-2", "ComfyUI", "python", "venv", "modeles", "sorties", "donnees", "telechargements", "__pycache__", "input", "output", "temp", "user", "models"}
EXT = (".pyc", ".log", ".exe")


def compile_(sortie, source, *options):
    r = subprocess.run([CSC, "/nologo", "/warnaserror", "/optimize", "/codepage:65001", "/target:winexe", "/out:" + sortie,
                        "/win32icon:photofacette.ico", "/win32manifest:photofacette.manifest", "/resource:logo.png,logo.png",
                        "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", *options, source], cwd=ICI)
    if r.returncode:
        sys.exit(r.returncode)


def fichiers():
    for dossier, sous, noms in os.walk(RACINE):
        sous[:] = sorted(d for d in sous if d not in SAUF)
        for n in sorted(noms):
            if not n.endswith(EXT) and n not in ("langue.txt", ".gitignore", ".gitattributes"):
                yield os.path.join(dossier, n)


if __name__ == "__main__":
    compile_(os.path.join(RACINE, "Photofacette.exe"), "Photofacette.cs")
    with tempfile.TemporaryDirectory() as t:
        archive = os.path.join(t, "photofacette.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for f in [*fichiers(), os.path.join(RACINE, "Photofacette.exe")]:
                z.write(f, os.path.relpath(f, RACINE).replace(os.sep, "/"))
            print(len(z.namelist()), "fichiers")
        sortie = os.path.join(RACINE, "Photofacette-Setup.exe")
        compile_(sortie, "Installateur.cs", f"/resource:{archive},photofacette.zip", "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll")
    print(sortie, os.path.getsize(sortie) // 1000, "Ko")
