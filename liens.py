"""Captures automatiques d'un modele 3D, a partir d'un lien Sketchfab ou d'un fichier du PC, sous 8 ou 10 angles.

- lien Sketchfab : la visionneuse officielle s'ouvre dans un Chrome (ou Edge) invisible et neuf, sans tes comptes ; on y prend des
  photos, comme avec une capture d'ecran. Le fichier du modele n'est jamais recupere.
- fichier 3D : photos faites par Blender.
Chaque photo est prise sur fond noir puis sur fond blanc : la difference donne un detourage exact, sans IA.
La position exacte de l'appareil est rendue avec les photos : fidelite.py n'a plus a la deviner, et les details tombent au bon endroit.
Un lien n'est accepte que si l'oeuvre est publique, sous une licence libre qui permet de la refaire, et sans la marque « NoAI »
de son auteur : voir autorisation(). Pour un fichier, l'appli ne peut rien verifier : c'est a toi d'avoir l'accord de l'auteur."""
import base64
import glob
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from langue import tr

# vue : azimut (dans le sens de cameras.NOMINAL) et hauteur, en degres
ANGLES = {"front": (0, 5), "left": (90, 5), "back": (180, 5), "right": (270, 5), "front_left": (45, 20), "back_left": (135, 20),
          "back_right": (225, 20), "front_right": (315, 20), "top": (0, 80), "bottom": (0, -80)}
CHAMP = 30.       # ouverture de l'appareil photo, en degres (resserree ensuite sur l'objet, vue par vue)
REMPLI = .9       # part du cadre occupee par l'objet au moment du reglage
SERRE = .94       # et dans les photos finales
FICHIERS = (".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply")
API = "https://static.sketchfab.com/api/sketchfab-viewer-1.12.1.js"

PAGE = """<!doctype html><meta charset="utf-8"><style>body{margin:0}iframe{width:1024px;height:1024px;border:0}</style>
<iframe id="f" allow="autoplay; fullscreen"></iframe><script src="%s"></script><script>
let api;
const dis = (ou, quoi) => fetch(ou, {method: "POST", body: quoi});
const dors = ms => new Promise(r => setTimeout(r, ms));
const p = (nom, ...a) => new Promise((ok, ko) => {
  const t = setTimeout(() => ko(nom + " sans reponse"), 30000);
  api[nom](...a, (e, r) => { clearTimeout(t); nom === "getPostProcessing" ? ok(r || e) : e ? ko(nom + " : " + JSON.stringify(e)) : ok(r); });
});
async function travaille() {
  for (;;) {
    const o = await (await fetch("/ordre")).json();
    if (o.fin) return;
    if (o.attends) continue;
    try {
      let r = null;
      for (const [nom, ...a] of o.appels) r = nom === "dors" ? await dors(a[0]) || r : await p(nom, ...a);
      await dis("/reponse", JSON.stringify({n: o.n, r: r === undefined ? null : r}));
    } catch (e) { await dis("/reponse", JSON.stringify({n: o.n, erreur: String(e)})); }
  }
}
new Sketchfab(document.getElementById("f")).init("%s", {
  autostart: 1, preload: 1, camera: 0, animation_autoplay: 0, ui_infos: 0, ui_controls: 0, ui_stop: 0, ui_hint: 0,
  ui_annotations: 0, max_texture_size: 4096, dnt: 1,
  success: a => { api = a; a.start(); a.addEventListener("viewerready", travaille); },
  error: () => dis("/reponse", JSON.stringify({n: 0, erreur: "la visionneuse Sketchfab ne demarre pas (modele supprime, prive, ou lien incomplet ?)"}))
});
</script>"""


def navigateur():
    for base in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), os.environ.get("LOCALAPPDATA")):
        for fin in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
            if base and os.path.exists(os.path.join(base, fin)):
                return os.path.join(base, fin)
    raise RuntimeError(tr("ni Chrome ni Edge sur ce PC", "neither Chrome nor Edge on this PC"))


class Visionneuse:
    """La visionneuse Sketchfab dans un navigateur invisible, pilotee par une petite page locale."""

    def __init__(self, uid):
        self.ordres, self.reponses, self.n, moi = queue.Queue(), queue.Queue(), 0, self

        class Page(BaseHTTPRequestHandler):
            def envoie(self, texte, genre):
                b = texte.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", genre + "; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/ordre":
                    try:
                        o = moi.ordres.get(timeout=20)
                    except queue.Empty:
                        o = {"attends": 1}
                    self.envoie(json.dumps(o), "application/json")
                else:
                    self.envoie(PAGE % (API, uid), "text/html")

            def do_POST(self):
                moi.reponses.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.envoie("ok", "text/plain")

            def log_message(self, *a):
                pass

        self.serveur = ThreadingHTTPServer(("127.0.0.1", 0), Page)
        self.serveur.daemon_threads = True
        threading.Thread(target=self.serveur.serve_forever, daemon=True).start()
        self.profil = tempfile.mkdtemp(prefix="photofacette_navigateur_")
        self.chrome = subprocess.Popen(
            [navigateur(), "--headless=new", f"--user-data-dir={self.profil}", "--no-first-run", "--no-default-browser-check",
             "--mute-audio", "--window-size=1100,1100", "--ignore-gpu-blocklist", "--disable-background-timer-throttling",
             "--disable-renderer-backgrounding", f"http://127.0.0.1:{self.serveur.server_port}/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.ordres.put({"fin": 1})
        subprocess.run(["taskkill", "/PID", str(self.chrome.pid), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        self.serveur.shutdown()
        self.serveur.server_close()
        for _ in range(10):  # Windows garde les fichiers du navigateur ouverts un instant
            shutil.rmtree(self.profil, ignore_errors=True)
            if not os.path.exists(self.profil):
                break
            time.sleep(.5)

    def fais(self, *appels, delai=120):
        self.n += 1
        self.ordres.put({"n": self.n, "appels": appels})
        try:
            r = self.reponses.get(timeout=delai)
        except queue.Empty:
            raise RuntimeError(tr("la visionneuse Sketchfab ne repond pas (connexion internet ? lien supprime ou prive ?)",
                                  "the Sketchfab viewer does not answer (internet connection? link deleted or private?)")) from None
        if "erreur" in r:
            raise RuntimeError(r["erreur"])
        return r["r"]

    teinte = None  # reglages de couleur choisis par l'auteur du modele (cf. couleurs_auteur)

    def couleurs_auteur(self):
        """Garde les reglages de couleur et de contraste de l'auteur, sans les effets qui debordent de l'objet (halo, flou, vignette)."""
        r = self.fais(["getPostProcessing"]) or {}
        couleur = ("toneMapping", "colorBalance")
        if r.get("enable") and any(r.get(k + "Enable") for k in couleur):
            self.teinte = {"enable": True, **{k: k.startswith(couleur) for k in r if k.endswith("Enable") and not k.startswith(couleur)}}

    def photo(self, oeil, cible, taille, couleurs=False):
        """Photo detouree (RGBA) depuis `oeil`. couleurs : avec les teintes choisies par l'auteur."""
        self.fais(["setCameraLookAt", list(oeil), list(cible), 0], ["dors", 500])
        n, b = (self._image(f, taille) for f in (0, 1))
        r = detoure(n, b)
        if couleurs and self.teinte:  # le detourage se fait sans effets, les couleurs avec
            self.fais(["setPostProcessing", self.teinte], ["dors", 300])
            c = self._image(0, taille)
            self.fais(["setPostProcessing", {"enable": False}], ["dors", 200])
            a = np.asarray(r)[..., 3:].astype(np.float32) / 255
            r = Image.fromarray(np.dstack([np.where(a > 0, c / np.maximum(a, .03), 0).clip(0, 255), a * 255]).round().astype(np.uint8), "RGBA")
        return r

    def _image(self, fond, taille):
        r = self.fais(["setBackground", {"color": [fond] * 3}], ["dors", 400], ["getScreenShot", taille, taille, "image/png"])
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(r.split(",", 1)[1]))).convert("RGB")).astype(np.float32)


def detoure(noir, blanc):
    """Couleurs et transparence exactes, d'apres la meme photo sur fond noir et sur fond blanc."""
    coin = lambda a: np.median(np.concatenate([a[:4, :4].reshape(-1, 3), a[:4, -4:].reshape(-1, 3)]), 0)
    n0, b0 = coin(noir), coin(blanc)
    if (b0 - n0).min() < 60:
        raise RuntimeError(tr("le fond de la visionneuse ne change pas de couleur : detourage impossible",
                              "the viewer's background does not change colour: the object cannot be cut out"))
    a = np.clip(1 - ((blanc - noir) / (b0 - n0)).mean(-1), 0, 1)
    a[a < .03] = 0
    # une ombre restante : du noir a moitie transparent, et pas seulement sur un bord
    ombre = (a > 0) & (a < .75) & ((noir - n0 * (1 - a[..., None])).max(-1) < 10 * a)
    a[ombre] = 0
    c = np.where(a[..., None] > 0, (noir - n0 * (1 - a[..., None])) / np.maximum(a[..., None], .03), 0).clip(0, 255)
    return Image.fromarray(np.dstack([c, a * 255]).round().astype(np.uint8), "RGBA")


def axes(azimut, hauteur):
    """Axes de l'appareil (droite, haut, arriere), en colonnes. Z en haut, face avant vers -Y, comme dans cameras.py."""
    a, e = math.radians(azimut), math.radians(hauteur)
    arriere = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    droite = np.array([math.cos(a), math.sin(a), 0.])
    return np.stack([droite, np.cross(arriere, droite), arriere], 1)


def oeil(cible, azimut, hauteur, distance):
    return np.array(cible) + distance * axes(azimut, hauteur)[:, 2]


def resserre(bords, distance):
    """Pour que l'objet remplisse la photo : decalage de l'appareil (vers la droite, vers le haut) et ouverture en degres.
    L'appareil ne s'approche pas : la perspective reste la meme."""
    t = math.tan(math.radians(CHAMP) / 2)
    demi = max(bords[2] - bords[0], bords[3] - bords[1]) / 2
    return (distance * t * (bords[0] + bords[2]) / 2, -distance * t * (bords[1] + bords[3]) / 2), math.degrees(2 * math.atan(t * demi / SERRE))


def appareil(azimut, hauteur, distance, decale=(0, 0), champ=CHAMP):
    m = np.eye(4)
    m[:3, :3] = axes(azimut, hauteur)
    m[:3, 3] = m[:3, :3] @ [*decale, distance]
    return {"c2w": m.tolist(), "fov": champ}


def cadre(photo):
    """Bords de l'objet dans la photo, en fraction du cadre depuis le centre (gauche, haut, droite, bas)."""
    y, x = np.where(np.asarray(photo)[..., 3] > 128)
    if not len(x):
        raise RuntimeError(tr("rien de visible dans la visionneuse", "nothing visible in the viewer"))
    h, l = np.asarray(photo).shape[:2]
    return np.array([x.min() / l, y.min() / h, (x.max() + 1) / l, (y.max() + 1) / h]) * 2 - 1


# licences qui permettent de refaire l'oeuvre. Absentes : "nd" (pas d'oeuvre derivee), les licences de la boutique, et aucune licence
LIBRES = {"by": "CC Attribution", "by-sa": tr("CC Attribution - partage a l'identique", "CC Attribution-ShareAlike"),
          "by-nc": tr("CC Attribution - pas d'usage commercial", "CC Attribution-NonCommercial"),
          "by-nc-sa": tr("CC Attribution - pas d'usage commercial - partage a l'identique", "CC Attribution-NonCommercial-ShareAlike"),
          "cc0": tr("CC0, domaine public", "CC0, public domain")}


def _lis(adresse):
    with urllib.request.urlopen(urllib.request.Request(adresse, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        if r.status != 200:  # 202 : page vide, Sketchfab n'a pas vraiment repondu
            raise OSError(f"reponse {r.status}")
        return r.read().decode("utf-8", "replace")


def autorisation(uid):
    """Le credit a donner a l'auteur, si l'oeuvre peut etre reprise ; sinon une erreur qui dit pourquoi. Dans le doute, c'est non."""
    try:
        fiche = json.loads(_lis("https://api.sketchfab.com/v3/models/" + uid))
        page = _lis(f"https://sketchfab.com/models/{uid}/embed")
        licence, auteur = (fiche.get("license") or {}).get("slug"), fiche["user"]["displayName"]
        marques = [str(t.get("slug", "")).lower() for t in fiche["tags"]]
        protege = fiche["isProtected"]
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404, 410):
            raise ValueError(tr("cette oeuvre est privee ou n'existe plus : Photofacette ne la photographie pas",
                                "this work is private or no longer exists: Photofacette will not photograph it")) from None
        raise ValueError(tr(f"Sketchfab ne repond pas (erreur {e.code}) : impossible de savoir si l'auteur est d'accord. Reessaie plus tard",
                            f"Sketchfab does not answer (error {e.code}): there is no way to know whether the author agrees. Try again later")) from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(tr("impossible de verifier que l'auteur est d'accord (connexion internet ?). Reessaie plus tard",
                            "could not check whether the author agrees (internet connection?). Try again later")) from None
    balises = " ".join(re.findall(r"<meta\b[^>]*>", page, re.I)).lower()
    if "noai" in balises or "noimageai" in balises or {"noai", "no-ai"} & set(marques):
        raise ValueError(tr("l'auteur de cette oeuvre refuse qu'elle serve a une IA (marque « NoAI ») : Photofacette ne la photographie pas",
                            "the author of this work does not allow its use with AI (\"NoAI\" tag): Photofacette will not photograph it"))
    if protege or licence not in LIBRES:
        raise ValueError(tr("cette oeuvre est reservee : son auteur ne l'a pas mise sous une licence qui permet de la refaire. "
                            "Choisis un modele telechargeable sous licence Creative Commons",
                            "this work is reserved: its author did not choose a licence that allows adaptations. "
                            "Choose a downloadable model under a Creative Commons licence"))
    return tr(f"Modele de {auteur}, licence {LIBRES[licence]}. Garde ce credit si tu montres ou partages le resultat.",
              f"Model by {auteur}, licence: {LIBRES[licence]}. Keep this credit if you show or share the result.")


def sketchfab(uid, taille, avant, suivi, angles):
    with Visionneuse(uid) as v:
        suivi(.05, tr("Ouverture de la visionneuse Sketchfab", "Opening the Sketchfab viewer"))
        depart = v.fais(["getCameraLookAt"], delai=150)
        try:  # pose fixe : sinon l'objet bouge d'une photo a l'autre
            if v.fais(["getAnimations"]):
                v.fais(["pause"], ["seekTo", 0], ["dors", 300])
        except RuntimeError:
            pass
        try:
            v.couleurs_auteur()
        except RuntimeError:
            pass
        v.fais(["setPostProcessing", {"enable": False}], ["setFov", CHAMP], ["dors", 300])
        try:  # l'ombre au sol ne fait pas partie de l'objet
            v.fais(["setEnvironment", {"shadowEnabled": False}], ["dors", 500])
        except RuntimeError:
            pass
        p, c = np.array(depart["position"], float), np.array(depart["target"], float)
        if avant is None:  # l'auteur ouvre presque toujours son modele de face ou de trois quarts : le cote le plus proche
            avant = round(math.degrees(math.atan2(p[0] - c[0], -(p[1] - c[1]))) / 90) * 90
        suivi(.1, tr("Reglage du cadrage", "Adjusting the framing"))
        d, t = np.linalg.norm(p - c) * 2.5, math.tan(math.radians(CHAMP) / 2)
        for tour in range(6):  # centre et taille de l'objet, d'apres la face et le profil
            b = [cadre(v.photo(oeil(c, avant + a, 0, d), c, 512)) for a in (0, 90)]
            if max(np.abs(z).max() for z in b) > .97:  # coupe par le bord : on recule
                d *= 1.8
                continue
            a = math.radians(avant)
            droite, fond = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            milieu = [((z[0] + z[2]) / 2, (z[1] + z[3]) / 2) for z in b]
            c = c + d * t * (droite * milieu[0][0] + fond * milieu[1][0] - np.array([0, 0, 1]) * (milieu[0][1] + milieu[1][1]) / 2)
            grand = max(max(z[2] - z[0], z[3] - z[1]) / 2 for z in b)
            d2 = d * grand / REMPLI
            fini = abs(d2 / d - 1) < .06 and np.abs(milieu).max() < .03
            d = d2
            if fini:
                break
        photos, appareils = {}, {}
        for i, (nom, (az, el)) in enumerate(angles.items()):
            suivi(.15 + .8 * i / len(angles), tr(f"Photo {i + 1} sur {len(angles)}", f"Photo {i + 1} of {len(angles)}"))
            for _ in range(4):
                b = cadre(v.photo(oeil(c, avant + az, el, d), c, 512))
                if np.abs(b).max() < .99:
                    break
                d *= 1.15  # plus large en diagonale : on recule
            decale, champ = resserre(b, d)
            for _ in range(3):
                ici = c + axes(avant + az, el)[:, :2] @ decale
                v.fais(["setFov", champ])
                photos[nom], appareils[nom] = v.photo(oeil(ici, avant + az, el, d), ici, taille, True), appareil(az, el, d, decale, champ)
                if np.abs(cadre(photos[nom])).max() < .995:
                    break
                champ *= 1.05
            v.fais(["setFov", CHAMP])
        return photos, appareils


def blender():
    f = sorted(glob.glob(os.path.join(os.environ.get("PROGRAMFILES", ""), "Blender Foundation", "Blender *", "blender.exe")))
    if not f:
        raise RuntimeError(tr("Blender n'est pas installe : il sert a photographier les fichiers 3D", "Blender is not installed: it is needed to photograph 3D files"))
    return f[-1]


def fichier(chemin, taille, avant, suivi, angles):
    suivi(.1, tr("Photos du fichier 3D dans Blender", "Photographing the 3D file in Blender"))
    d = tempfile.mkdtemp(prefix="photofacette_photos_")
    try:
        p = subprocess.run([blender(), "-b", "--factory-startup", "--disable-autoexec", "-P", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "liens_blender.py"), "--", chemin, d, json.dumps({v: (a + (avant or 0), e) for v, (a, e) in angles.items()}),
                            str(CHAMP), str(taille), str(SERRE)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=1800)
        photos = {v: os.path.join(d, v + ".png") for v in angles}
        if not all(os.path.exists(f) for f in photos.values()):
            raise RuntimeError(tr("Blender n'a pas pu photographier ce fichier : ", "Blender could not photograph this file: ") + (p.stderr or p.stdout).strip()[-300:])
        r = {}
        for v, f in photos.items():
            with Image.open(f) as im:
                r[v] = im.convert("RGBA")
        with open(os.path.join(d, "cadrage.json"), encoding="utf-8") as f:
            cadrage = json.load(f)
        return r, {v: appareil(a, e, *cadrage[v]) for v, (a, e) in angles.items()}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def empreinte(image):
    """De quoi reconnaitre une photo prise ici, meme apres un passage par l'interface."""
    return np.asarray(image.convert("RGBA").convert("RGBa").resize((32, 32), Image.BOX)).astype(int)


def connus(images, memoire):
    """Appareils des images, si toutes viennent telles quelles de `memoire` ({vue: (empreinte, appareil)}), sinon None."""
    r = {}
    for v, im in images.items():
        e, a = (memoire or {}).get(v, (None, None))
        if e is None or np.abs(np.array(e) - empreinte(im)).max() > 2:
            return None
        r[v] = a
    return r


def captures(lien, avant=None, taille=2048, suivi=lambda part, texte: None, nombre=10,
             note=lambda texte: None):
    """({vue: photo detouree}, {vue: appareil}) pour un lien Sketchfab ou un fichier 3D. avant : cote de l'objet pris comme face (degres), None = automatique.
    nombre : 10 = tous les angles ; 8 = tout autour, sans le dessus ni le dessous.
    note : recoit le credit a donner a l'auteur d'un modele Sketchfab."""
    angles = {v: a for v, a in ANGLES.items() if nombre > 8 or v not in ("top", "bottom")}
    lien = (lien or "").strip().strip('"')
    if not lien:
        raise ValueError(tr("colle d'abord un lien Sketchfab, ou le chemin d'un fichier 3D", "paste a Sketchfab link first, or the path of a 3D file"))
    if re.match(r"https?://", lien):
        hote = (urlparse(lien).hostname or "").lower()
        uid = re.search(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", urlparse(lien).path)
        if (hote == "sketchfab.com" or hote.endswith(".sketchfab.com")) and uid:
            suivi(.02, tr("Verification des droits de l'oeuvre", "Checking the rights of the work"))
            note(autorisation(uid.group()))
            return sketchfab(uid.group(), taille, avant, suivi, angles)
        raise ValueError(tr("ce lien n'est pas celui d'un modele Sketchfab. Pour un autre site, enregistre le fichier 3D puis donne son chemin",
                            "this is not the link of a Sketchfab model. For another site, save the 3D file and give its path"))
    if not os.path.isfile(lien):
        raise ValueError(tr("fichier introuvable : ", "file not found: ") + lien)
    if not lien.lower().endswith(FICHIERS):
        raise ValueError(tr("format non pris en charge. Formats possibles : ", "unsupported format. Supported formats: ") + ", ".join(FICHIERS))
    return fichier(os.path.abspath(lien), taille, avant, suivi, angles)
