"""
Facette : image -> modele 3D (100% local, gratuit)
Moteur : Hunyuan3D-2 / 2mv (Tencent) + FlashVDM.
Lancement : double-clic sur Facette.exe, ou sur Lancer.bat pour voir les messages  (ou: venv\\Scripts\\python app.py)

Optimisations :
  - FlashVDM (decodage du volume ~25x plus rapide) sur tous les modeles
  - Qualite = 30 etapes (au lieu de 50, difference invisible), Rapide = Turbo 5 etapes
  - modele construit directement sur le GPU en fp16 (chargement 3x plus rapide)
  - modele par defaut precharge + "chauffe" au demarrage, en arriere-plan
  - modeles deja charges gardes en RAM : changer de mode prend ~2 s au lieu de ~30 s
  - suppression d'arriere-plan sur GPU, sautee si l'image est deja detouree
  - textures : Hunyuan3D-Paint turbo ; rasteriseur en PyTorch pur (rasteriseur.py), sans compilation

Qualite :
  - detourage precis (bria-rmbg) : u2net effacait des parties fines (lame d'epee...)
  - toutes les vues fournies servent aussi aux couleurs, pas seulement la vue avant
  - etape "anti-reflets" de Tencent facultative : elle effacait le metal et les motifs fins
  - vues de texture agrandies par IA (agrandisseur.py) au lieu d'etre etirees
  - GLB avec normales lissees (pas de facettes) et matiere non metallique (couleurs non assombries)
  - mode "Fidelite maximale" (fidelite.py) : forme Pixal3D calee sur l'image, puis vraies couleurs de l'image
    reportees dessus. Utilise le ComfyUI installe sur ce PC, sans rien y modifier ; mode cache s'il est absent.
  - ce mode accepte jusqu'a 10 vues (diagonales, dessus, dessous), grave les details des images dans la surface et rend
    pareils les deux cotes d'un objet symetrique (relief.py)
  - photos automatiques a partir d'un lien Sketchfab ou d'un fichier 3D (liens.py)
  - relief refait par Direct3D-V3 entre la sculpture et les couleurs (affinage.py) ; etape sautee s'il n'est pas installe
  - impression 3D : piece etanche, parois epaissies, base plate, en millimetres (impression.py)
"""
import os
import sys
import gc
import time
import shutil
import functools
import tempfile
import threading
import traceback
from collections import OrderedDict

import chemins

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = chemins.MODELES
os.makedirs(MODELS_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", MODELS_DIR)
os.environ.setdefault("HY3DGEN_MODELS", os.path.join(MODELS_DIR, "hy3dgen"))
os.environ.setdefault("U2NET_HOME", os.path.join(MODELS_DIR, "rembg"))
# torch rend aussitot a Windows la memoire des modeles deplaces (sinon l'appli garde ~6 Go pour rien) ; a poser avant son import
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if not os.path.isdir(os.path.join(chemins.HUNYUAN, "hy3dgen")):
    sys.exit(f"Hunyuan3D-2 est introuvable dans {chemins.HUNYUAN}. Il n'est pas fourni avec Facette : voir README.fr.md")
sys.path.insert(0, chemins.HUNYUAN)

import torch  # importe avant onnxruntime : fournit les DLL CUDA a rembg
import gradio as gr
import numpy as np
import trimesh
from PIL import Image
from rembg import new_session, remove

from hy3dgen.shapegen import (Hunyuan3DDiTFlowMatchingPipeline, FaceReducer,
                              FloaterRemover, DegenerateFaceRemover)

try:  # rasteriseur compile de Tencent (optionnel) ; sinon equivalent PyTorch pur, sans compilation
    import custom_rasterizer  # noqa: F401
except ImportError:
    import rasteriseur
    sys.modules["custom_rasterizer"] = rasteriseur
from hy3dgen.texgen import Hunyuan3DPaintPipeline, pipelines as texgen_pipelines
from hy3dgen.texgen.differentiable_renderer import mesh_render
from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover
from agrandisseur import VuesAgrandies
from comblement import meshVerticeInpaint
import affinage
import fidelite
import impression
import liens
import polissage
import pixal3d
mesh_render.meshVerticeInpaint = meshVerticeInpaint  # comblement.py : plus rapide

OUTPUT_DIR = os.path.join(ROOT, "sorties")
os.makedirs(OUTPUT_DIR, exist_ok=True)

if not torch.cuda.is_available():
    print("[!] Aucune carte graphique CUDA detectee : la generation sera tres lente.")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Mode -> (modele 1 vue, modele multi-vues, etapes par defaut)
MODES = {
    "Qualite (~20 s)": (("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"),
                        ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv"), 30),
    "Rapide (~4 s)": (("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0-turbo"),
                      ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"), 5),
}
FIDELITE = "Fidelite maximale (~8 a 20 min)"  # la forme "Qualite" y sert de repere, Pixal3D fait le modele final
if DEVICE == "cuda" and not pixal3d.manque():
    MODES = {FIDELITE: MODES["Qualite (~20 s)"], **MODES}
else:
    print(f"[!] Mode \"Fidelite maximale\" indisponible : {pixal3d.manque() or 'pas de carte graphique CUDA'}")
DEFAULT_MODE = list(MODES)[0]
MAX_CACHED = 3  # modeles gardes en RAM (~5 Go chacun)
PAINT_KEY = ("tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0-turbo")  # texturation (~15 Go sur disque)
TEXTURE_FACES = 100000  # triangles max avant texturation si aucune limite n'est choisie

_lock = threading.Lock()          # un seul acces GPU a la fois
_tasks = set()                    # creations en cours, jusqu'a l'enregistrement du fichier (le verrou, lui, est relache avant)


def counted(fn):
    """Signale une creation en cours, pour que Facette.exe ne ferme pas tout sans demander."""
    @functools.wraps(fn)  # garde la signature : Gradio y cherche la barre de progression
    def run(*args, **kwargs):
        task = object()
        _tasks.add(task)
        try:
            return fn(*args, **kwargs)
        finally:
            _tasks.discard(task)
    return run


_cache: "OrderedDict[tuple, Hunyuan3DDiTFlowMatchingPipeline]" = OrderedDict()
_active = {"key": None}
_paint = {"pipe": None}
floater, degenerate, reducer = FloaterRemover(), DegenerateFaceRemover(), FaceReducer()


class OptionalDelight:
    """Etape "anti-reflets" de Tencent, rendue facultative. Elle neutralise la lumiere de l'image mais efface
    aussi le metal et les motifs fins. Modele charge seulement si l'option est cochee."""

    def __init__(self, config):
        self.config, self.model, self.enabled = config, None, False

    def __call__(self, image):
        if self.enabled:
            if self.model is None:
                self.model = Light_Shadow_Remover(self.config)
            self.model.pipeline.to(DEVICE)
            return self.model(image)
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(white, image).convert("RGB").resize((512, 512), Image.LANCZOS)

    def release(self):
        if self.model is not None:
            self.model.pipeline.to("cpu")


texgen_pipelines.Light_Shadow_Remover = OptionalDelight  # utilise par Hunyuan3DPaintPipeline


def _paint_to(device):
    models = _paint["pipe"].models
    models["multiview_model"].pipeline.to(device)
    if device == "cpu":
        models["delight_model"].release()


def release_gpu():
    """Renvoie en RAM le modele actuellement sur le GPU (forme ou texture)."""
    key = _active["key"]
    if key is None:
        return
    if key == PAINT_KEY:
        _paint_to("cpu")
    elif key in _cache:
        _cache[key].to("cpu")
    _active["key"] = None
    gc.collect()
    torch.cuda.empty_cache()


def free_everything():
    """Oublie tous les modeles, sur le GPU et en RAM : Pixal3D a besoin de toute la place. Ils seront recharges au besoin."""
    _active["key"] = None  # sans passer par release_gpu : recopier en RAM un modele qu'on oublie ne sert a rien
    _cache.clear()
    _paint["pipe"] = None
    gc.collect()
    torch.cuda.empty_cache()


def get_paint_pipeline():
    """Pipeline de texturation sur le GPU (charge une fois, puis garde en RAM)."""
    if _active["key"] == PAINT_KEY:
        return _paint["pipe"]
    release_gpu()
    t = time.time()
    if _paint["pipe"] is None:
        print(f"[*] Chargement du modele de texture {PAINT_KEY[1]} depuis {MODELS_DIR} "
              "(telechargement au premier usage, ~15 Go)...")
        # Tencent telecharge tout le dossier ; on saute unet/*.safetensors (3,7 Go) que le code
        # n'utilise pas (il charge unet/diffusion_pytorch_model.bin)
        from huggingface_hub import snapshot_download
        from huggingface_hub.file_download import are_symlinks_supported
        # Bug huggingface_hub : ce test, fait pendant le telechargement en parallele, laisse d'autres fils
        # tenter des liens symboliques que Windows refuse (WinError 1314). Le faire d'abord, seul.
        are_symlinks_supported()
        for attempt in range(1, 4):  # une coupure reseau ne doit pas faire tout echouer ; reprend ou il en etait
            try:
                path = snapshot_download(PAINT_KEY[0],
                                         allow_patterns=["hunyuan3d-delight-v2-0/*", f"{PAINT_KEY[1]}/*"],
                                         ignore_patterns=[f"{PAINT_KEY[1]}/unet/*.safetensors"])
                break
            except Exception as e:
                print(f"[!] Telechargement du modele de texture interrompu (essai {attempt}/3) : {e}")
                if attempt == 3:
                    raise RuntimeError("telechargement du modele de texture impossible "
                                       "(verifie la connexion internet)") from e
                time.sleep(5)
        pipe = Hunyuan3DPaintPipeline.from_pretrained(path, subfolder=PAINT_KEY[1])
        pipe.models["multiview_model"] = VuesAgrandies(pipe.models["multiview_model"], pipe.models["delight_model"],
                                                       os.path.join(MODELS_DIR, "realesrgan"), DEVICE)
        _paint["pipe"] = pipe
    else:
        _paint_to(DEVICE)
    print(f"[*] Modele de texture pret en {time.time() - t:.0f} s")
    _active["key"] = PAINT_KEY
    return _paint["pipe"]


def get_pipeline(key):
    """Renvoie le pipeline demande sur le GPU ; les autres restent en RAM."""
    if _active["key"] == key:
        return _cache[key]
    release_gpu()
    if key in _cache:
        t = time.time()
        _cache[key].to(DEVICE)
        _cache.move_to_end(key)
        print(f"[*] {key[1]} remis sur le GPU en {time.time() - t:.1f} s")
    else:
        t = time.time()
        print(f"[*] Chargement de {key[0]}/{key[1]} depuis {MODELS_DIR} "
              "(telechargement au premier usage)...")
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            key[0], subfolder=key[1], use_safetensors=True, device=DEVICE)
        pipe.enable_flashvdm()
        _cache[key] = pipe
        while len(_cache) > MAX_CACHED:
            _cache.popitem(last=False)
        print(f"[*] Modele pret en {time.time() - t:.0f} s")
    _active["key"] = key
    return _cache[key]


def preprocess(views: dict, force_rembg: bool) -> dict:
    """Detoure les vues qui ne le sont pas deja. bria-rmbg est precis mais demande ~9 Go de VRAM : le modele
    3D lui laisse la place (retour en RAM), puis la session est fermee. S'il echoue (VRAM prise par un jeu
    par exemple), u2net prend le relais."""
    todo = [k for k, v in views.items() if force_rembg or v.mode != "RGBA" or v.getextrema()[3][0] >= 250]
    cut = {}
    for name in ("bria-rmbg", "u2net") if todo else ():
        try:
            release_gpu()
            session = new_session(name, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            for k in todo:
                cut[k] = remove(views[k].convert("RGB"), session=session, bgcolor=[255, 255, 255, 0])
            break
        except Exception as e:
            print(f"[!] Detourage {name} en echec : {type(e).__name__}: {str(e)[:200]}")
            if name == "u2net":
                raise
        finally:
            session = None  # rend la VRAM
            gc.collect()
    return {k: cut.get(k, v).convert("RGBA") for k, v in views.items()}


def smooth_normals(mesh):
    """Normales lissees, identiques des deux cotes d'une couture UV. Sans normales dans le fichier,
    les visionneuses 3D affichent le maillage a facettes."""
    _, same = np.unique(mesh.vertices, axis=0, return_inverse=True)  # sommets dedoubles par le depliage UV
    same = same.reshape(-1)
    tri = mesh.vertices[mesh.faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # longueur = aire : pondere la moyenne
    corners = same[mesh.faces].ravel()
    n = np.stack([np.bincount(corners, np.repeat(face_n[:, a], 3), same.max() + 1) for a in range(3)], 1)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(length > 1e-20, n / np.maximum(length, 1e-20), [0.0, 0.0, 1.0])
    return n[same]


def export_glb(mesh, path):
    """GLB avec normales lissees et matiere explicite : si "metallicFactor" manque, la norme glTF
    suppose du metal pur, ce qui assombrit les couleurs partout (apercu, Blender, Unity...)."""
    out = mesh.copy()
    mat = getattr(out.visual, "material", None)
    if mat is None:
        mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[200, 200, 200, 255])
        out.visual = trimesh.visual.TextureVisuals(material=mat)
    elif hasattr(mat, "to_pbr"):  # materiau simple cree par la texturation
        mat = mat.to_pbr()
        out.visual.material = mat
    mat.metallicFactor, mat.roughnessFactor = 0.0, 0.8
    out.vertex_normals = smooth_normals(out)
    out.export(path, include_normals=True)


def warmup():
    """Precharge le modele par defaut et fait une generation a vide (compile les noyaux CUDA)."""
    try:
        with _lock:
            t = time.time()
            dummy = Image.open(os.path.join(ROOT, "Hunyuan3D-2", "assets", "example_images",
                                            "004.png")).convert("RGBA")
            dummy = preprocess({"front": dummy}, True)["front"]
            pipe = get_pipeline(MODES[DEFAULT_MODE][0])
            with torch.inference_mode():
                pipe(image=dummy, num_inference_steps=8, octree_resolution=256, num_chunks=200000,
                     output_type="trimesh")
            print(f"[*] Logiciel pret (prechauffe en {time.time() - t:.0f} s)")
    except Exception as e:  # la prechauffe ne doit jamais empecher le lancement
        print(f"[!] Prechauffe ignoree : {e}")


@torch.inference_mode()
@counted
def generate(image, left, back, right, force_rembg, mode, steps, guidance, octree, max_faces, seed,
             texture, delight, fmt, front_left=None, back_left=None, back_right=None, front_right=None, top=None, bottom=None,
             symmetry=True, details=1.25, cameras=None, polish=1., refine=True, print_height=100, print_machine="Filament",
             progress=gr.Progress()):
    if image is None:
        raise gr.Error("Ajoute d'abord une image (vue avant).")
    if texture and DEVICE != "cuda":
        raise gr.Error("Les textures demandent une carte graphique CUDA : decoche \"Textures\".")
    times = {}
    t0 = t = time.time()
    progress(0.02, desc="En attente du GPU / prechauffage")
    with _lock:
        progress(0.05, desc="Suppression de l'arriere-plan")
        given = {"front": image, "left": left, "back": back, "right": right}
        if mode == FIDELITE:  # les autres modes ne connaissent que les 4 vues principales
            given.update(front_left=front_left, back_left=back_left, back_right=back_right, front_right=front_right,
                         top=top, bottom=bottom)
        unused = mode != FIDELITE and any(v is not None for v in (front_left, back_left, back_right, front_right, top, bottom))
        everything = preprocess({k: v for k, v in given.items() if v is not None}, force_rembg)
        views = {k: v for k, v in everything.items() if k in ("front", "left", "back", "right")}
        img, extra = views["front"], {k: v for k, v in views.items() if k != "front"}
        multiview = bool(extra)
        times["fond"] = time.time() - t; t = time.time()

        progress(0.15, desc="Chargement du modele" + (" multi-vues" if multiview else ""))
        pipe = get_pipeline(MODES[mode][1 if multiview else 0])
        times["modele"] = time.time() - t; t = time.time()

        progress(0.3, desc="Generation de la forme 3D")

        def shape(pipe, cond):
            return pipe(image=cond, num_inference_steps=int(steps), guidance_scale=float(guidance),
                        octree_resolution=int(octree), num_chunks=200000,
                        generator=torch.Generator(DEVICE).manual_seed(int(seed)),
                        output_type="trimesh")[0]

        mesh = shape(pipe, views if multiview else img)
        times["3D"] = time.time() - t; t = time.time()

    faithful, faithful_error, polished, unpolished = None, "", "", None
    if mode == FIDELITE:
        t = time.time()
        try:
            with _lock:
                pipe = None
                free_everything()
                faithful = os.path.join(tempfile.gettempdir(), f"facette_fidele_{os.getpid()}.glb")

                def make(first):
                    return fidelite.fabrique(everything, degenerate(floater(mesh)), faithful, int(seed), faces=int(max_faces) or 400000,
                                             reglages={"symetrie": bool(symmetry), "details": float(details), "affinage": bool(refine)},
                                             appareils=liens.connus(everything, cameras), arret_si_inverse=first,
                                             suivi=lambda part, texte: progress(0.4 + 0.55 * part, desc=texte))

                try:
                    measured = make(True)
                except fidelite.CotesInverses:  # forme faite avec les cotes a l'envers : il peut y manquer une patte
                    progress(0.4, desc="Gauche et droite etaient inversees : la forme est refaite dans le bon sens")
                    everything = fidelite.echange(everything)
                    views = {k: v for k, v in everything.items() if k in ("front", "left", "back", "right")}
                    extra = {k: v for k, v in views.items() if k != "front"}
                    mesh = shape(get_pipeline(MODES[mode][1]), views)
                    free_everything()
                    measured = make(False)
                    measured["cotes_echanges"] = True
                if polish > 0:
                    progress(0.96, desc="Polissage")
                    try:  # une panne du polissage ne fait pas perdre le modele
                        smooth = faithful[:-4] + "_poli.glb"
                        strength = float(polish)
                        if measured.get("affinage", {}).get("garde"):  # surface deja propre : a pleine force, trous et rivets s'effacent
                            strength *= .25
                        polissage.polit(faithful, smooth, strength)
                        unpolished, faithful, polished = faithful, smooth, f"\nPolissage : force {strength:g}"
                    except Exception as e:
                        traceback.print_exc()
                        polished = f"\n[!] Polissage en echec, modele rendu sans polissage. Cause : {str(e)[:200]}"
                    torch.cuda.empty_cache()
            print(f"[*] Fidelite maximale : {measured}")
            mesh = trimesh.load(faithful, force="mesh", process=False)
            if not texture:
                mesh.visual = trimesh.visual.ColorVisuals()
        except Exception as e:  # on finit avec le mode "Qualite" plutot que de ne rien rendre
            traceback.print_exc()
            if faithful and os.path.exists(faithful):
                os.remove(faithful)
            faithful, faithful_error, unpolished = None, f"{type(e).__name__}: {e}", None
        times["fidelite"] = time.time() - t

    if faithful is None:
        progress(0.5 if texture else 0.85, desc="Nettoyage du maillage")
        mesh = degenerate(floater(mesh))
    # la texturation (depliage UV) est tres lente sur un maillage trop dense
    limit = int(max_faces) if max_faces else (TEXTURE_FACES if texture else 0)
    if faithful is None and limit and len(mesh.faces) > limit:
        progress(0.55 if texture else 0.9, desc="Simplification du maillage")
        mesh = reducer(mesh, max_facenum=limit)

    tex_error = ""
    if texture and faithful is None:
        t = time.time()
        progress(0.6, desc="Texturation (couleurs) - en attente du GPU")
        plain = mesh.copy()  # la texturation modifie le maillage : copie pour garder la forme si elle echoue
        try:
            with _lock:
                progress(0.62, desc="Chargement du modele de texture (1re fois : telechargement)")
                paint = get_paint_pipeline()
                paint.models["delight_model"].enabled = bool(delight)
                progress(0.65, desc="Texturation (couleurs)")
                mesh = paint(mesh, image=[img, *extra.values()])  # toutes les vues, comme l'exemple de Tencent
        except Exception as e:  # on rend quand meme la forme, sans couleurs
            traceback.print_exc()
            mesh, texture = plain, False
            tex_error = f"{type(e).__name__}: {e}"
            gc.collect()
            torch.cuda.empty_cache()
        times["texture"] = time.time() - t
    t = time.time()

    def write_glb(path):
        if faithful and texture:  # deja complet : matiere, relief et normales
            shutil.copyfile(faithful, path)
        else:
            export_glb(mesh, path)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    ext = fmt.lower()
    note = ""
    out_path = os.path.join(OUTPUT_DIR, f"modele_{stamp}.{ext}")
    if ext == "obj":
        mesh.vertex_normals = smooth_normals(mesh)  # ecrites dans le fichier ; sinon rendu a facettes
    if texture and ext == "obj":  # .obj + .mtl + .png : un dossier par modele
        folder = os.path.join(OUTPUT_DIR, f"modele_{stamp}")
        os.makedirs(folder, exist_ok=True)
        out_path = os.path.join(folder, f"modele_{stamp}.obj")
        mesh.export(out_path, mtl_name=f"modele_{stamp}.mtl")
        note = "\nOBJ : garde le dossier entier (.obj + .mtl + .png)"
    elif texture and ext == "ply":  # PLY : texture convertie en couleurs par sommet
        colored = mesh.copy()
        colored.visual = mesh.visual.to_color()
        colored.export(out_path)
        note = "\nPLY : couleurs par sommet (moins fines que la texture du GLB)"
    elif ext == "glb":
        write_glb(out_path)
    elif ext != "stl":
        mesh.export(out_path)
    preview = out_path
    if ext != "glb" and (texture or ext != "obj"):  # l'apercu ne lit que glb/obj (sans texture pour obj)
        preview = os.path.join(tempfile.gettempdir(), f"apercu_{stamp}.glb")
        write_glb(preview)
    if ext == "stl":  # une panne de la preparation ne fait pas perdre le modele
        progress(0.97, desc="Preparation pour l'impression 3D")
        try:
            note = "\n" + impression.texte(impression.prepare(preview, out_path, float(print_height), print_machine.lower()))
        except Exception as e:
            traceback.print_exc()
            mesh.export(out_path)
            note = f"\n[!] Preparation pour l'impression en echec, STL brut. Cause : {str(e)[:200]}"
        if texture:
            note += "\nSTL : ce format ne garde pas les couleurs (seulement la forme)"
    raw = preview if preview.endswith(".glb") else None  # ce que le bouton "Polir" reprendra
    if unpolished:
        if texture:
            raw = os.path.join(OUTPUT_DIR, f"modele_{stamp}_non_poli.glb")
            shutil.copyfile(unpolished, raw)
            polished += f" - version non polie gardee : {raw}"
        os.remove(unpolished)
    times["export"] = time.time() - t

    others = [VIEW_NAMES[k] for k in (everything if faithful else views) if k != "front"]
    vues = "avant + " + ", ".join(others) if others else "avant seule"
    detail = " | ".join(f"{k} {v:.1f}s" for k, v in times.items())
    info = (f"Termine en {time.time() - t0:.1f} s  ({detail})\n"
            f"Vues : {vues} - {len(mesh.vertices):,} sommets, {len(mesh.faces):,} triangles"
            f" - textures : {'oui' if texture else 'non'}\n"
            f"Fichier : {out_path}{note}")
    if faithful:
        info += (f"\nFidelite : contour identique a {np.mean(list(measured['contours'].values())):.1%}, "
                 f"{measured['part_photo']:.0%} de la surface coloree directement avec "
                 f"{'tes images' if others else 'ton image'}")
        if measured.get("appareils_connus"):
            info += "\nPhotos prises par l'appli : positions exactes utilisees"
        if measured.get("vues_ignorees"):
            info += ("\n[!] Vues non utilisees, leur contour ne correspond pas a l'objet : "
                     + ", ".join(VIEW_NAMES[k] for k in measured["vues_ignorees"]))
        if measured.get("cotes_echanges"):
            info += "\nLes vues gauche et droite etaient inversees : corrige automatiquement"
        refined = measured.get("affinage")
        if refined and refined["garde"]:
            info += f"\nRelief refait par Direct3D-V3 en {refined['secondes']} s, d'apres {len(refined['vues'])} image(s)"
        elif refined:
            info += ("\n[!] Relief de Direct3D-V3 ecarte : "
                     + (refined.get("erreur") or "il s'eloignait du contour des images") + ". Le modele d'avant est garde")
        info += polished
        os.remove(faithful)
    if unused:
        info += "\nLes diagonales, le dessus et le dessous ne servent qu'en mode Fidelite maximale : non utilises ici"
    if faithful_error:
        info += (f"\n[!] Fidelite maximale en echec, modele fait en mode Qualite. Cause : {faithful_error[:300]}"
                 "\n    (detail dans la fenetre noire, ou dans le journal de Facette.exe : %LOCALAPPDATA%\\Facette\\journal.txt)")
    if tex_error:
        info += (f"\n[!] Textures en echec, modele exporte sans couleurs. Cause : {tex_error[:300]}"
                 "\n    (detail dans la fenetre noire, ou dans le journal de Facette.exe : %LOCALAPPDATA%\\Facette\\journal.txt ; relance la generation pour reessayer)")
    return img, preview, out_path, info, raw


@counted
def polish_model(other, force, last, progress=gr.Progress()):
    """Bouton "Polir" : le dernier modele genere, ou un autre fichier GLB. Ecrit un nouveau fichier, n'en modifie aucun."""
    source = other or last
    if not source or not os.path.exists(source):
        raise gr.Error("Genere d'abord un modele, ou choisis un fichier GLB a polir.")
    if not source.lower().endswith(".glb"):
        raise gr.Error("Le polissage ne lit que les fichiers GLB.")
    t0 = time.time()
    name = os.path.splitext(os.path.basename(source))[0].replace("_non_poli", "")
    out_path = os.path.join(OUTPUT_DIR, f"{name}_poli_{time.strftime('%Y%m%d_%H%M%S')}.glb")
    progress(0.1, desc="En attente du GPU")
    with _lock:
        progress(0.3, desc="Polissage")
        try:
            report = polissage.polit(source, out_path, float(force))
        except (ValueError, KeyError, IndexError) as e:
            raise gr.Error(f"Ce fichier ne peut pas etre poli : {e}")
        finally:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    return out_path, out_path, f"Poli en {time.time() - t0:.0f} s (force {force:g}) : {report}\nFichier : {out_path}"


@counted
def print_model(other, height, machine, last, progress=gr.Progress()):
    """Bouton "Preparer pour l'impression" : le dernier modele genere, ou un autre fichier GLB. Ecrit un STL, ne modifie rien."""
    source = other or last
    if not source or not os.path.exists(source):
        raise gr.Error("Genere d'abord un modele, ou choisis un fichier GLB a imprimer.")
    if not source.lower().endswith(".glb"):
        raise gr.Error("La preparation ne lit que les fichiers GLB.")
    t0 = time.time()
    name = os.path.splitext(os.path.basename(source))[0].replace("_non_poli", "")
    out_path = os.path.join(OUTPUT_DIR, f"{name}_impression_{time.strftime('%Y%m%d_%H%M%S')}.stl")
    try:
        report = impression.prepare(source, out_path, float(height), machine.lower(), suivi=lambda part, texte: progress(part, desc=texte))
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Ce fichier ne peut pas etre prepare : {str(e)[:200]}")
    return out_path, f"Pret a imprimer en {time.time() - t0:.0f} s\n{impression.texte(report)}\nFichier : {out_path}"


VIEW_NAMES = {"front": "avant", "left": "gauche", "back": "arriere", "right": "droite", "front_left": "avant gauche",
              "back_left": "arriere gauche", "back_right": "arriere droite", "front_right": "avant droite",
              "top": "dessus", "bottom": "dessous"}


PHOTO_COUNTS = {"8 photos (tout autour)": 8, "10 photos (+ dessus et dessous)": 10}
FRONTS = {"Automatique": None, "Tourner de 90 deg": 90, "Tourner de 180 deg": 180, "Tourner de 270 deg": 270, "Tel quel": 0}


def take_photos(link, front, number, progress=gr.Progress()):
    """Photographie le modele d'un lien Sketchfab ou d'un fichier 3D, et remplit les cases des vues."""
    try:
        progress(0.02, desc="En attente du GPU")
        with _lock:
            release_gpu()
            photos, cameras = liens.captures(link, FRONTS[front], suivi=lambda part, texte: progress(part, desc=texte),
                                             nombre=PHOTO_COUNTS[number], note=lambda texte: gr.Info(texte, duration=20))
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Photos impossibles : {str(e)[:300]}")
    # la position exacte de chaque photo accompagne les images : le modele en est bien plus precis
    return [photos.get(k) for k in VIEW_NAMES] + [{k: (liens.empreinte(photos[k]).tolist(), cameras[k]) for k in photos}]


def on_mode(mode):
    return gr.update(value=MODES[mode][2])


# --- nom, couleurs et logo (dessine par application/logo.py) ---
MIMOSA = gr.themes.Color("#fffaeb", "#fff0b8", "#ffe48a", "#ffd75c", "#ffcd42", "#ffc72e", "#ee9b00", "#a86400", "#7d4a00", "#573300", "#3a2200")
ENCRE = gr.themes.Color("#f6f7fb", "#eceff6", "#d9deea", "#bcc5d9", "#8f9bb8", "#66738f", "#46536f", "#2c3a5c", "#1a2747", "#101b33", "#0a1224")
HABILLAGE = dict(
    theme=gr.themes.Base(primary_hue=MIMOSA, neutral_hue=ENCRE, font=[gr.themes.Font(f) for f in ("Segoe UI", "system-ui", "sans-serif")],
                         font_mono=[gr.themes.Font(f) for f in ("Consolas", "monospace")]).set(
        button_primary_background_fill="*primary_500", button_primary_background_fill_hover="*primary_400",
        button_primary_background_fill_dark="*primary_500", button_primary_background_fill_hover_dark="*primary_400",
        button_primary_text_color="*neutral_900", button_primary_text_color_dark="*neutral_900",
        link_text_color="*primary_700", link_text_color_dark="*primary_300"),
    css=".facette{display:flex;align-items:center;gap:16px;padding:8px 0 12px} .facette svg{height:56px;width:auto;flex:none} "
        ".facette h1{font-size:30px;line-height:1.1;margin:0;font-weight:600} .facette p{margin:4px 0 0;opacity:.8}",
    head='<meta name="theme-color" content="#101b33">', favicon_path=os.path.join(ROOT, "application", "logo.png"))


def busy() -> bool:
    """Une creation tourne-t-elle ? Demande par Facette.exe avant de tout arreter."""
    return bool(_tasks)


with gr.Blocks(title="Facette") as demo:
    with open(os.path.join(ROOT, "application", "marque.svg"), encoding="utf-8") as mark:
        gr.HTML(f'<div class="facette">{mark.read()}<div><h1>Facette</h1><p>Tes photos deviennent un modele 3D, gratuitement et sur ton PC. '
                "Pour un bon resultat : un seul objet entier, bien eclaire, sur un fond simple.</p>"
                "<p>Version pour le reste du monde : la licence de Hunyuan3D-2 (Tencent) exclut l'Union europeenne, le Royaume-Uni "
                "et la Coree du Sud. Projet independant, sans lien avec Tencent.</p></div></div>")
    gr.api(busy, api_name="occupe", queue=False)
    with gr.Row():
        with gr.Column():
            gr.Markdown("**Deux facons de donner les photos** : 8 ou 10 prises toutes seules a partir d'un lien, "
                        "ou 4 que tu mets toi-meme (avant, gauche, arriere, droite).")
            with gr.Accordion("Avec un lien : 8 ou 10 photos automatiques", open=True):
                gr.Markdown("Colle un lien **Sketchfab**, ou le chemin d'un fichier 3D de ton PC (GLB, OBJ, FBX, STL, PLY) : l'appli prend "
                            "les photos et remplit les cases ci-dessous. Environ 1 minute, gratuit et sans compte. "
                            "Les oeuvres privees, reservees ou marquees « NoAI » par leur auteur sont refusees. Pour un fichier, "
                            "il te faut l'accord de l'auteur.")
                link = gr.Textbox(label="Lien ou fichier", placeholder="https://sketchfab.com/3d-models/...")
                photo_number = gr.Radio(list(PHOTO_COUNTS), value=list(PHOTO_COUNTS)[-1], label="Nombre de photos",
                                        info="8 : presque aussi fidele, un peu plus rapide. 10 : si le dessus ou le dessous compte.")
                with gr.Row():
                    front_side = gr.Dropdown(list(FRONTS), value="Automatique", label="Cote pris comme face avant",
                                             info="A changer si la vue avant n'est pas la bonne.")
                    photo_btn = gr.Button("Prendre les photos")
            gr.Markdown("**A la main : 4 photos**")
            inp = gr.Image(label="Vue AVANT (obligatoire)", type="pil", image_mode="RGBA", format="png",
                           sources=["upload", "clipboard"])
            with gr.Accordion("Gauche, arriere, droite - pour un arriere fidele", open=True):
                gr.Markdown("Ajoute des photos du **meme objet**, tourne d'un quart de tour a chaque fois. **Case Gauche** : sur la "
                            "photo, l'avant de l'objet (la tete d'un animal) est a gauche. **Case Droite** : il est a droite.")
                with gr.Row():
                    v_left = gr.Image(label="Gauche (avant a gauche)", type="pil", image_mode="RGBA", format="png",
                                      sources=["upload", "clipboard"], height=215)
                    v_back = gr.Image(label="ARRIERE", type="pil", image_mode="RGBA", format="png",
                                      sources=["upload", "clipboard"], height=215)
                    v_right = gr.Image(label="Droite (avant a droite)", type="pil", image_mode="RGBA", format="png",
                                       sources=["upload", "clipboard"], height=215)
            more = []
            with gr.Accordion("Diagonales, dessus, dessous (Fidelite maximale) - remplies par le lien, facultatif a la main", open=False,
                              visible=FIDELITE in MODES):
                gr.Markdown("Elles precisent les zones que les 4 vues montrent mal. Meme objet, meme pose, meme eclairage. "
                            "Tourne l'objet dans le meme sens que pour les vues ci-dessus : 45, 135, 225 et 315 deg.")
                for row in (("front_left", "back_left", "back_right"), ("front_right", "top", "bottom")):
                    with gr.Row():
                        for k in row:
                            more.append(gr.Image(label=VIEW_NAMES[k].capitalize(), type="pil", image_mode="RGBA", format="png",
                                                 sources=["upload", "clipboard"], height=215))
            mode = gr.Radio(list(MODES), value=DEFAULT_MODE, label="Mode",
                            info="Fidelite maximale : le modele est sculpte puis colore pour coller a ton image. Plus long. "
                                 "Les autres modes donnent un apercu rapide." if FIDELITE in MODES else None)
            texture = gr.Checkbox(value=True, label="Textures (couleurs de l'objet)",
                                  info="Ajoute du temps de calcul ; la 1re fois, telecharge le modele de texture (~15 Go).")
            with gr.Accordion("Options avancees", open=False):
                rm_bg = gr.Checkbox(label="Forcer la suppression de l'arriere-plan "
                                          "(sinon : automatique si l'image n'est pas deja detouree)", value=False)
                steps = gr.Slider(1, 100, value=MODES[DEFAULT_MODE][2], step=1, label="Etapes de generation")
                guidance = gr.Slider(1, 15, value=5.0, step=0.5, label="Fidelite a l'image (guidance)")
                octree = gr.Slider(256, 512, value=384, step=64,
                                   label="Resolution du maillage (plus haut = plus de details)")
                max_faces = gr.Slider(0, 400000, value=0, step=10000,
                                      label="Limite de triangles (0 = automatique : 400 000 en fidelite maximale, "
                                            "100 000 avec textures, sinon aucune)")
                seed = gr.Number(value=1234, precision=0, label="Graine (change-la pour une autre variante)")
                delight = gr.Checkbox(value=False, label="Retirer les reflets et ombres de l'image",
                                      info="Couleurs neutres, a re-eclairer dans un jeu. Efface le metal et les details fins. "
                                           "Sans effet en fidelite maximale.")
                symmetry = gr.Checkbox(value=True, visible=FIDELITE in MODES, label="Symetrie gauche-droite (fidelite maximale)",
                                       info="Seulement si l'objet est symetrique, et seulement la ou les deux cotes se "
                                            "ressemblent : une epee ou un sac d'un seul cote n'est pas touche.")
                details = gr.Slider(0, 2, value=1.25, step=0.25, visible=FIDELITE in MODES,
                                    label="Details sculptes d'apres l'image (fidelite maximale, 0 = aucun)")
                polish = gr.Slider(0, 2, value=1, step=0.25, visible=FIDELITE in MODES,
                                   label="Polissage (fidelite maximale, 0 = aucun)",
                                   info="Enleve le grain et les micro-bosses, garde les rivets, les trous et les aretes. "
                                        "La version non polie est gardee a cote.")
                refine = gr.Checkbox(value=not affinage.manque(), interactive=not affinage.manque(), visible=FIDELITE in MODES,
                                     label="Relief refait par Direct3D-V3 (fidelite maximale, + 3 a 10 min)",
                                     info="Trous, rivets et bords plus nets. Sert a partir de deux images ; plus il y a de vues droites "
                                          "(avant, arriere, cotes, dessus), plus c'est fidele." if not affinage.manque() else
                                          f"Indisponible : {affinage.manque()}")
            fmt = gr.Radio(["GLB", "OBJ", "STL", "PLY"], value="GLB", label="Format d'export",
                           info="STL = impression 3D (piece etanche, reglages a droite) ; GLB/OBJ = Blender, Unity, etc.")
            btn = gr.Button("Generer le modele 3D", variant="primary")
        with gr.Column():
            processed_img = gr.Image(label="Image pretraitee", interactive=False, height=220)
            viewer = gr.Model3D(label="Apercu 3D (clic + glisser pour tourner)",
                                clear_color=[0.15, 0.15, 0.15, 1.0], height=450)
            dl = gr.File(label="Telecharger le modele")
            info = gr.Textbox(label="Infos", lines=3)
            with gr.Accordion("Polir un modele (grain, micro-bosses)", open=False):
                gr.Markdown("Polit le dernier modele genere, ou un autre fichier GLB. Un **nouveau fichier** est cree : "
                            "l'original n'est pas modifie. Quelques secondes suffisent, essaie plusieurs forces.")
                other = gr.File(label="Autre modele GLB (facultatif)", file_types=[".glb"], height=100)
                force = gr.Slider(0.25, 2, value=1, step=0.25, label="Force (1 = normal ; 2 efface aussi des petits details)")
                polish_btn = gr.Button("Polir")
            with gr.Accordion("Imprimer en 3D", open=False):
                gr.Markdown("Cree un fichier STL pret pour le logiciel de ton imprimante : etanche, plein, parois trop fines epaissies, "
                            "dessous aplati. Sans couleurs. **1 a 3 minutes** ; l'original n'est pas modifie.")
                print_other = gr.File(label="Autre modele GLB (facultatif)", file_types=[".glb"], height=100)
                print_height = gr.Slider(20, 300, value=100, step=5, label="Hauteur de la piece (mm)")
                print_machine = gr.Radio(["Filament", "Resine"], value="Filament", label="Type d'imprimante",
                                         info="Epaisseur minimale : 0,8 mm en filament, 0,5 mm en resine")
                print_btn = gr.Button("Preparer pour l'impression")
    mode.change(on_mode, mode, steps)
    views_ui = dict(zip(("front", "left", "back", "right", "front_left", "back_left", "back_right", "front_right", "top", "bottom"),
                        (inp, v_left, v_back, v_right, *more)))
    photo_cameras, last_raw = gr.State(None), gr.State(None)
    photo_btn.click(take_photos, [link, front_side, photo_number], [views_ui[k] for k in VIEW_NAMES] + [photo_cameras])
    btn.click(generate, [inp, v_left, v_back, v_right, rm_bg, mode, steps, guidance, octree, max_faces, seed,
                         texture, delight, fmt, *more, symmetry, details, photo_cameras, polish, refine, print_height, print_machine],
              [processed_img, viewer, dl, info, last_raw])
    polish_btn.click(polish_model, [other, force, last_raw], [viewer, dl, info])
    print_btn.click(print_model, [print_other, print_height, print_machine, last_raw], [dl, info])

    ex_dir = os.path.join(chemins.HUNYUAN, "assets", "example_images")
    if os.path.isdir(ex_dir):
        files = sorted(f for f in os.listdir(ex_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        gr.Examples([os.path.join(ex_dir, f) for f in files[:12]], inputs=inp, label="Exemples")

if __name__ == "__main__":
    print(f"[*] Modeles stockes dans : {MODELS_DIR}")
    threading.Thread(target=warmup, daemon=True).start()
    demo.queue(default_concurrency_limit=1).launch(inbrowser="FACETTE_FENETRE" not in os.environ, server_name="127.0.0.1", **HABILLAGE)
