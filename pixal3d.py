"""
Pixal3D pour l'appli : lance ComfyUI (deja installe sur ce PC) le temps d'une generation, lui envoie les calculs
et recupere les fichiers. Rien n'est modifie dans le dossier de ComfyUI : ses noeuds en plus sont dans comfy_photofacette/.

    with Atelier() as a:
        a.calcule(graphe)
"""
import ctypes
import ctypes.wintypes as w
import json
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from PIL import Image

import chemins
from langue import tr

ICI = os.path.dirname(os.path.abspath(__file__))
COMFYUI = chemins.COMFYUI
POIDS = os.path.join(chemins.MODELES, "comfyui")
# copie facultative des memes fichiers sur un disque plus rapide. On peut l'effacer sans rien casser
RAPIDES = os.path.join(chemins.DONNEES, "poids-rapides")
# Deux versions de Pixal3D. Avec une seule image, "plusieurs" etire souvent l'objet en profondeur ou invente des morceaux :
# "une" est meilleure sur 7 images nouvelles sur 9 (les objets de demonstration connus ne montraient pas la difference).
PIXAL3D = {"une": "pixal3d_int8_convrot.safetensors", "plusieurs": "pixal3d_multiview_int8_convrot.safetensors"}
MOGE = "moge_1_vitl_fp16.safetensors"  # la version 1 est sous licence MIT ; les suivantes sont non commerciales
DETOURAGE = "birefnet.safetensors"  # BiRefNet, licence MIT
FICHIERS = [*(("diffusion_models", f) for f in PIXAL3D.values()), ("clip_vision", "dino_v3_L_naf_fp32.safetensors"),
            ("vae", "trellis_2_shape_vae_bf16.safetensors"), ("vae", "trellis_2_texture_vae_bf16.safetensors"),
            ("geometry_estimation", MOGE), ("background_removal", DETOURAGE)]
PHOTOS = "photos.npz"  # images et cameras, pour savoir quelles fentes de la sculpture combler (fentes.py)
REFERENCE = "reference.npz"  # forme de Hunyuan3D-2 posee sur l'ebauche, dans le dossier d'entree de l'atelier


def manque():
    """Ce qui empeche d'utiliser Pixal3D sur ce PC ; texte vide si tout est la."""
    if not os.path.exists(os.path.join(COMFYUI, "main.py")) or not os.path.exists(_python()):
        return tr("ComfyUI introuvable dans", "ComfyUI not found in") + f" {COMFYUI}"
    absents = [f for d, f in FICHIERS if not os.path.exists(os.path.join(POIDS, d, f))]
    return tr(f"fichiers de poids absents dans {POIDS} : ", f"weight files missing from {POIDS}: ") + ", ".join(absents) if absents else ""


def _poids():
    """Le dossier de poids a lire : la copie rapide si elle est complete, sinon l'original."""
    taille = lambda *f: os.path.getsize(os.path.join(*f)) if os.path.exists(os.path.join(*f)) else -1
    return RAPIDES if all(taille(RAPIDES, *f) == taille(POIDS, *f) for f in FICHIERS) else POIDS


def _python():
    return os.path.join(COMFYUI, "venv", "Scripts", "python.exe")


class _Groupe:
    """Groupe de processus Windows : tout est ferme d'un coup, meme si l'appli est tuee en plein calcul."""

    class _Info(ctypes.Structure):
        _fields_ = [("a", w.LARGE_INTEGER), ("b", w.LARGE_INTEGER), ("drapeaux", w.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD),
                    ("io", ctypes.c_ulonglong * 6), ("m", ctypes.c_size_t * 4)]

    def __init__(self, proc):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = w.HANDLE
        k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        k.TerminateJobObject.argtypes, k.CloseHandle.argtypes = [w.HANDLE, w.UINT], [w.HANDLE]
        self.job, info = k.CreateJobObjectW(None, None), self._Info()
        info.drapeaux = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not (k.SetInformationJobObject(self.job, 9, ctypes.byref(info), ctypes.sizeof(info))
                and k.AssignProcessToJobObject(self.job, int(proc._handle))):
            print(tr("[!] Groupe de processus non cree, erreur", "[!] Process group not created, error"), ctypes.get_last_error())

    def ferme(self):
        self.k.TerminateJobObject(self.job, 1)
        self.k.CloseHandle(self.job)


class Atelier:
    def __init__(self, dossier=None):
        """dossier : dossier de travail (images d'entree dans `in`, resultats dans `out`) ; temporaire par defaut."""
        self.temporaire = dossier is None
        self.dossier = dossier or tempfile.mkdtemp(prefix="photofacette_pixal3d_")
        self.entrees, self.sorties = os.path.join(self.dossier, "in"), os.path.join(self.dossier, "out")

    def commande(self, port):
        return [_python(), os.path.join(COMFYUI, "main.py"), "--port", str(port), "--base-directory", os.path.join(ICI, "comfy_photofacette"),
                "--models-directory", _poids(), "--input-directory", self.entrees, "--output-directory", self.sorties,
                "--temp-directory", os.path.join(self.dossier, "temp"), "--user-directory", os.path.join(self.dossier, "user"),
                "--database-url", "sqlite:///:memory:", "--disable-auto-launch", "--offline",
                # laisse de la memoire au reste du PC : sinon ComfyUI la remplit jusqu'a 2 Go libres, et en reserve jusqu'a 13 Go que
                # Windows ne peut pas reprendre. Generation complete : 6,8 Go libres au plus bas au lieu de 4,1, sans temps perdu
                "--cache-none", "--disable-pinned-memory"]

    def __enter__(self):
        for d in ("in", "out", "temp", "user"):
            os.makedirs(os.path.join(self.dossier, d), exist_ok=True)
        with socket.socket() as s:  # un port libre : aucun conflit avec un ComfyUI deja ouvert
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.journal = open(os.path.join(self.dossier, "comfyui.log"), "w", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
        self.proc = subprocess.Popen(
            self.commande(port),
            cwd=self.dossier, env=env, stdout=self.journal, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.groupe = _Groupe(self.proc)
        try:
            fin = time.time() + 180
            while True:
                try:
                    self._demande("/system_stats", delai=2)
                    return self
                except (OSError, ValueError):
                    if self.proc.poll() is not None or time.time() > fin:
                        raise RuntimeError(tr("ComfyUI ne demarre pas : ", "ComfyUI does not start: ") + self._fin_du_journal())
                    time.sleep(.5)
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        self.groupe.ferme()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            pass
        self.journal.close()
        if self.temporaire:
            shutil.rmtree(self.dossier, ignore_errors=True)

    def _fin_du_journal(self, n=600):
        self.journal.flush()
        with open(self.journal.name, encoding="utf-8", errors="replace") as f:
            return f.read()[-n:]

    def _demande(self, chemin, donnees=None, delai=60):
        corps = json.dumps(donnees).encode() if donnees is not None else None
        r = urllib.request.Request(self.url + chemin, corps, {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=delai) as f:
            t = f.read()
        return json.loads(t) if t else None

    def calcule(self, graphe, limite=3600, bat=None):
        """Lance un graphe et attend la fin. Renvoie {noeud: sorties}. bat(secondes) : appele regulierement pendant l'attente."""
        try:
            numero = self._demande("/prompt", {"prompt": graphe})["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(tr("ComfyUI refuse le calcul : ", "ComfyUI refused the job: ") + e.read().decode(errors="replace")[:800]) from e
        debut = time.time()
        while time.time() < debut + limite:
            if bat:
                bat(time.time() - debut)
            if self.proc.poll() is not None:
                raise RuntimeError(tr("ComfyUI s'est arrete : ", "ComfyUI stopped: ") + self._fin_du_journal())
            try:
                h = self._demande(f"/history/{numero}")
            except OSError:  # serveur trop occupe pour repondre : on redemande
                h = {}
            if numero in h:
                if h[numero]["status"]["status_str"] == "success":
                    return h[numero]["outputs"]
                for nom, m in h[numero]["status"]["messages"]:
                    if nom == "execution_error":
                        raise RuntimeError(f"{m['node_type']} : {m['exception_message'].strip()[:500]}")
                raise RuntimeError(tr("calcul interrompu", "job interrupted"))
            time.sleep(.4)
        raise RuntimeError(tr(f"le calcul n'a pas fini en {limite // 60} minutes", f"the job did not finish within {limite // 60} minutes"))

    def fichier(self, prefixe):
        """Le dernier fichier enregistre sous ce prefixe (ComfyUI ajoute un numero)."""
        d, nom = os.path.split(os.path.join(self.sorties, prefixe))
        return os.path.join(d, max(f for f in os.listdir(d) if re.match(re.escape(nom) + r"_\d+[_.]", f)))


# ---------------------------------------------------------------- graphes

def n(classe, **entrees):
    return {"class_type": classe, "inputs": {k.replace("__", "."): v for k, v in entrees.items()}}


def camera(azimut, elevation, distance, fov):
    """Camera qui regarde le centre ; azimut 0 = de face, 90 = cote gauche de l'image de face tournee vers nous."""
    a, e = math.radians(azimut), math.radians(elevation)
    arr = (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))
    dr = (math.cos(a), math.sin(a), 0.)
    haut = (arr[1] * dr[2] - arr[2] * dr[1], arr[2] * dr[0] - arr[0] * dr[2], arr[0] * dr[1] - arr[1] * dr[0])
    return {"c2w": [[dr[i], haut[i], arr[i], arr[i] * distance] for i in range(3)] + [[0., 0., 0., 1.]], "fov": fov}


def de_face(fov):
    """Camera de Pixal3D pour une seule image : le cube unite remplit le cadre."""
    return camera(0, 0, .5 / math.tan(math.radians(fov) / 2), fov)


def g_mesures(images):
    """Champ de l'appareil (perspective), normales et profondeur de la surface visible, estimes par MoGe sur chaque image."""
    g = {"moge": n("LoadMoGeModel", model_name=MOGE)}
    for v, f in images.items():
        g[f"i_{v}"] = n("LoadImage", image=f)
        g[f"g_{v}"] = n("MoGeInference", moge_model=["moge", 0], image=[f"i_{v}", 0], resolution_level=9, fov_x_degrees=0.,
                        batch_size=1, force_projection=True, apply_mask=False, refine_steps=3)
        g[f"f_{v}"] = n("MoGeGeometryToFOV", moge_geometry=[f"g_{v}", 0], axis="horizontal", unit="degrees")
        g[f"champ_{v}"] = n("PreviewAny", source=[f"f_{v}", 0])
        g[f"n_{v}"] = n("MoGeRender", moge_geometry=[f"g_{v}", 0], output="normal_opengl")
        g[f"s_{v}"] = n("SaveImage", images=[f"n_{v}", 0], filename_prefix=f"normales_{v}")
        g[f"p_{v}"] = n("PhotofacetteProfondeur", moge_geometry=[f"g_{v}", 0], nom=f"profondeur_{v}")
    return g


def g_detourage(images):
    """L'objet, sans son arriere-plan : un masque par image (blanc = objet), enregistre dans detoure_<vue>."""
    g = {"fond": n("LoadBackgroundRemovalModel", bg_removal_name=DETOURAGE)}
    for v, f in images.items():
        g[f"i_{v}"] = n("LoadImage", image=f)
        g[f"m_{v}"] = n("RemoveBackground", bg_removal_model=["fond", 0], image=[f"i_{v}", 0])
        g[f"b_{v}"] = n("MaskToImage", mask=[f"m_{v}", 0])
        g[f"s_{v}"] = n("SaveImage", images=[f"b_{v}", 0], filename_prefix=f"detoure_{v}")
    return g


def detoure(images):
    """images : {vue: image}. Renvoie les memes avec un fond transparent."""
    with Atelier() as a:
        for v, im in images.items():
            im.convert("RGB").save(os.path.join(a.entrees, f"photo_{v}.png"))
        a.calcule(g_detourage({v: f"photo_{v}.png" for v in images}))
        r = {}
        for v, im in images.items():
            r[v] = im.convert("RGB")
            with Image.open(a.fichier(f"detoure_{v}")) as masque:
                r[v].putalpha(masque.convert("L").resize(im.size, Image.BILINEAR))
    return r


def g_reliefs(images):
    """Orientation de la surface en chaque pixel des images recadrees sur l'objet : le relief a sculpter (relief.py)."""
    g = {"moge": n("LoadMoGeModel", model_name=MOGE)}
    for v, f in images.items():
        g[f"i_{v}"] = n("LoadImage", image=f)
        g[f"g_{v}"] = n("MoGeInference", moge_model=["moge", 0], image=[f"i_{v}", 0], resolution_level=9, fov_x_degrees=0.,
                        batch_size=1, force_projection=True, apply_mask=False, refine_steps=0)
        g[f"n_{v}"] = n("MoGeRender", moge_geometry=[f"g_{v}", 0], output="normal_opengl")
        g[f"s_{v}"] = n("SaveImage", images=[f"n_{v}", 0], filename_prefix=f"relief_{v}")
    return g


def _tronc(images, cams):
    """Partie commune : modeles, vues et reglages de guidage du flux officiel."""
    g = {"clip": n("CLIPVisionLoader", clip_name="dino_v3_L_naf_fp32.safetensors"),
         "unet": n("UNETLoader", unet_name=PIXAL3D["une" if len(images) == 1 else "plusieurs"], weight_dtype="default"),
         "vae": n("VAELoader", vae_name="trellis_2_shape_vae_bf16.safetensors"),
         "cond": n("PhotofacetteCameras", clip_vision_model=["clip", 0], cameras=json.dumps(cams)),
         "vide": n("EmptyTrellis2LatentStructure", batch_size=1),
         "s1": n("CFGOverride", cfg=1., start_percent=.667, end_percent=1., model=["unet", 0]),
         "s2": n("RescaleCFG", multiplier=.7, model=["s1", 0]),
         "ms": n("ModelSamplingSD3", shift=5., model=["s2", 0]),
         "f1": n("CFGOverride", cfg=1., start_percent=.769, end_percent=1., model=["unet", 0]),
         "mf": n("RescaleCFG", multiplier=.5, model=["f1", 0])}
    for v, f in images.items():
        g[f"i_{v}"] = n("LoadImage", image=f)
        g["cond"]["inputs"][v] = [f"i_{v}", 0]
    return g


def _tirage(modele, source, latent, graine, etapes, cfg=7.5, ordre="normal"):
    return n("KSampler", model=[modele, 0], positive=[source, 0], negative=[source, 1], latent_image=latent, seed=graine,
             steps=etapes, cfg=cfg, sampler_name="euler", scheduler=ordre, denoise=1.)


def _ebauche(g, graine):
    """Volume grossier puis forme moyenne (quelques secondes). Renvoie le noeud de la forme."""
    k = str(graine)
    g[f"vol{k}"] = _tirage("ms", "cond", ["vide", 0], graine, 12)
    g[f"vox{k}"] = n("VaeDecodeStructureTrellis2", resolution="32", samples=[f"vol{k}", 0], vae=["vae", 0])
    g[f"e1{k}"] = n("Trellis2ShapeStage", positive=["cond", 0], negative=["cond", 1], voxel=[f"vox{k}", 0])
    g[f"moy{k}"] = _tirage("mf", f"e1{k}", [f"e1{k}", 2], graine, 20)
    return f"moy{k}"


def _enregistre(g, cle, maille, prefixe):
    g[f"glb{cle}"] = n("MeshToFile3D", mesh=[maille, 0])
    g[f"enr{cle}"] = n("Save3DAdvanced", filename_prefix=prefixe, viewport_state="", width=1024, height=1024, model_3d=[f"glb{cle}", 0])


def g_ebauches(images, cams, graines, faces=60000, prefixe="ebauche"):
    """Une ebauche par graine, enregistree dans <prefixe>_<graine>."""
    g = _tronc(images, cams)
    for s in graines:
        m = _ebauche(g, s)
        g[f"dec{s}"] = n("VaeDecodeShapeTrellis", samples=[m, 0], vae=["vae", 0])
        g[f"red{s}"] = n("DecimateMesh", mesh=[f"dec{s}", 0], target_face_count=faces, placement_mode="midpoint")
        _enregistre(g, s, f"red{s}", f"{prefixe}_{s}")
    return g


def g_modele(images, cams, graine, faces=400000, texture=4096, resolution=1536):
    """Le modele fini a partir de l'ebauche de cette graine (refaite a l'identique : quelques secondes)."""
    g = _tronc(images, cams)
    m = _ebauche(g, graine)
    g["vaet"] = n("VAELoader", vae_name="trellis_2_texture_vae_bf16.safetensors")
    g["e2"] = n("Trellis2UpsampleStage", target_resolution=resolution, positive=[f"e1{graine}", 0], negative=[f"e1{graine}", 1],
                shape_latent=[m, 0], vae=["vae", 0])
    g["fin"] = _tirage("mf", "e2", ["e2", 2], graine, 12, ordre="simple")
    g["dec"] = n("VaeDecodeShapeTrellis", samples=["fin", 0], vae=["vae", 0])
    g["e3"] = n("Trellis2TextureStage", positive=["e2", 0], negative=["e2", 1], shape_latent=["fin", 0])
    g["coul"] = _tirage("unet", "e3", ["e3", 2], graine, 12, cfg=1.)
    g["dect"] = n("VaeDecodeTextureTrellis", samples=["coul", 0], vae=["vaet", 0], shape_subdivides=["dec", 1])
    # interieur rempli, surface propre et fermee, facettes lissees, puis nombre de triangles raisonnable
    g["plein"] = n("PhotofacettePlein", mesh=["dec", 0], reference=REFERENCE, photos=PHOTOS)
    g["prop"] = n("RemeshMesh", mesh=["plein", 0], resolution=768, sign_mode="solid", sign_mode__fill=10., sign_mode__qef=False, band=1.,
                  project_back=0., fix_poles=False, smooth_iters=20, drop_small_components=.0005, precluster_max_verts=20000000)
    g["tri"] = n("PhotofacetteMiettes", mesh=["prop", 0], photos=PHOTOS)  # jette les miettes, mais pas une vraie piece fine mal soudee
    g["liss"] = n("PhotofacetteLissage", mesh=["tri", 0], sigma=.02, bas=16., haut=30.)
    g["red"] = n("DecimateMesh", mesh=["liss", 0], target_face_count=faces, placement_mode="midpoint")
    g["norm"] = n("MeshSmoothNormals", mesh=["red", 0], crease_angle=180.)
    g["uv"] = n("UnwrapMesh", mesh=["norm", 0], segmenter="pec", resolution=texture, padding=1, weld_distance=.0002)
    g["cuit"] = n("BakeTextureFromVoxel", mesh=["uv", 0], voxel_colors=["dect", 0], texture_size=texture, reference_mesh=["dec", 0])
    g["relief"] = n("BakeNormalMapFromMesh", low_poly=["uv", 0], high_poly=["liss", 0], resolution=2048, cage_distance=.05, ignore_backfaces=True)
    g["app"] = n("ApplyTextureToMesh", mesh=["uv", 0], base_color=["cuit", 0], metallic=["cuit", 1], roughness=["cuit", 2], normal_map=["relief", 0])
    g["doux"] = n("MeshSmoothNormals", mesh=["app", 0], crease_angle=180.)
    _enregistre(g, "f", "doux", "modele")
    return g
