"""
Photofacette : image -> modele 3D (100% local, gratuit)
Moteur : Pixal3D (mode "Fidelite maximale"). Hunyuan3D-2 (Tencent) est facultatif : s'il est installe a la main, des modes rapides s'ajoutent.
Lancement : double-clic sur Photofacette.exe, ou sur Lancer.bat pour voir les messages  (ou: venv\\Scripts\\python app.py)

Optimisations des modes rapides (Hunyuan3D-2) :
  - FlashVDM (decodage du volume ~25x plus rapide) sur tous les modeles
  - Qualite = 30 etapes (au lieu de 50, difference invisible), Rapide = Turbo 5 etapes
  - modele construit directement sur le GPU en fp16 (chargement 3x plus rapide)
  - modele par defaut precharge + "chauffe" au demarrage, en arriere-plan
  - modeles deja charges gardes en RAM : changer de mode prend ~2 s au lieu de ~30 s
  - suppression d'arriere-plan sur GPU, sautee si l'image est deja detouree
  - textures : Hunyuan3D-Paint turbo ; rasteriseur en PyTorch pur (rasteriseur.py), sans compilation

Qualite :
  - detourage precis (BiRefNet) : u2net effacait des parties fines (lame d'epee...)
  - toutes les vues fournies servent aussi aux couleurs, pas seulement la vue avant
  - etape "anti-reflets" de Tencent facultative : elle effacait le metal et les motifs fins
  - vues de texture agrandies par IA (agrandisseur.py) au lieu d'etre etirees
  - GLB avec normales lissees (pas de facettes) et matiere non metallique (couleurs non assombries)
  - mode "Fidelite maximale" (fidelite.py) : forme Pixal3D calee sur l'image, puis vraies couleurs de l'image
    reportees dessus. Utilise le ComfyUI installe sur ce PC, sans rien y modifier.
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
import modeles  # regle aussi ou ranger les poids : a importer en premier
from langue import tr

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = chemins.MODELES
# torch rend aussitot a Windows la memoire des modeles deplaces (sinon l'appli garde ~6 Go pour rien) ; a poser avant son import
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
# Hunyuan3D-2 est facultatif : il ne sert qu'aux modes rapides, et sa licence exclut certains pays (voir README.fr.md)
AVEC_HUNYUAN = os.path.isdir(os.path.join(chemins.HUNYUAN, "hy3dgen"))

import torch  # importe avant onnxruntime : fournit les DLL CUDA a rembg
import gradio as gr
import numpy as np
import trimesh
from PIL import Image
from rembg import new_session, remove

if AVEC_HUNYUAN:
    sys.path.insert(0, chemins.HUNYUAN)
    from hy3dgen.shapegen import pipelines as shape_pipelines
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

OUTPUT_DIR = os.path.join(ROOT, "sorties")
os.makedirs(OUTPUT_DIR, exist_ok=True)

if not torch.cuda.is_available():
    print(tr("[!] Aucune carte graphique CUDA detectee : la generation sera tres lente.",
             "[!] No CUDA graphics card found: making a model will be very slow."))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Mode -> (modele 1 vue, modele multi-vues, etapes par defaut) ; ces modes rapides demandent Hunyuan3D-2
QUALITE = tr("Qualite (~4 a 7 min)", "Quality (~4 to 7 min)")
MODES = {
    QUALITE: (modeles.UNE_VUE, modeles.PLUSIEURS_VUES, 30),
    tr("Rapide (~3 a 6 min)", "Fast (~3 to 6 min)"): (("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0-turbo"),
                                         ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"), 5),
}
FIDELITE = tr("Fidelite maximale (~8 a 20 min)", "Maximum fidelity (~8 to 20 min)")  # Pixal3D fait tout le modele, sans Hunyuan3D-2
if DEVICE == "cuda" and not pixal3d.manque():
    MODES = {FIDELITE: MODES[QUALITE], **(MODES if AVEC_HUNYUAN else {})}
else:
    if not AVEC_HUNYUAN:
        sys.exit(tr("Photofacette ne peut rien creer sur ce PC : ", "Photofacette cannot make anything on this PC: ")
                 + (pixal3d.manque() or tr("pas de carte graphique CUDA", "no CUDA graphics card")))
    print(tr("[!] Mode \"Fidelite maximale\" indisponible : ", "[!] \"Maximum fidelity\" mode unavailable: ")
          + (pixal3d.manque() or tr("pas de carte graphique CUDA", "no CUDA graphics card")))
DEFAULT_MODE = list(MODES)[0]
MAX_CACHED = 3  # modeles gardes en RAM (~5 Go chacun)
PAINT_KEY = ("tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0-turbo")  # texturation (~15 Go sur disque)
TEXTURE_FACES = 100000  # triangles max avant texturation si aucune limite n'est choisie

_lock = threading.Lock()          # un seul acces GPU a la fois
_tasks = set()                    # creations en cours, jusqu'a l'enregistrement du fichier (le verrou, lui, est relache avant)


def counted(fn):
    """Signale une creation en cours, pour que Photofacette.exe ne ferme pas tout sans demander."""
    @functools.wraps(fn)  # garde la signature : Gradio y cherche la barre de progression
    def run(*args, **kwargs):
        task = object()
        _tasks.add(task)
        try:
            return fn(*args, **kwargs)
        finally:
            _tasks.discard(task)
    return run


_cache = OrderedDict()  # modeles de forme de Hunyuan3D-2
_active = {"key": None}
_paint = {"pipe": None}
if AVEC_HUNYUAN:
    mesh_render.meshVerticeInpaint = meshVerticeInpaint  # comblement.py : plus rapide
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


if AVEC_HUNYUAN:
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
        print(tr(f"[*] Chargement du modele de texture {PAINT_KEY[1]} depuis {MODELS_DIR} (telechargement au premier usage, ~15 Go)...",
                 f"[*] Loading the texture model {PAINT_KEY[1]} from {MODELS_DIR} (downloaded the first time, ~15 GB)..."))
        # Tencent telecharge tout le dossier ; on saute unet/*.safetensors (3,7 Go) que le code
        # n'utilise pas (il charge unet/diffusion_pytorch_model.bin)
        path = modeles.telecharge(PAINT_KEY[0], ["hunyuan3d-delight-v2-0/*", f"{PAINT_KEY[1]}/*"], [f"{PAINT_KEY[1]}/unet/*.safetensors"])
        pipe = Hunyuan3DPaintPipeline.from_pretrained(path, subfolder=PAINT_KEY[1])
        pipe.models["multiview_model"] = VuesAgrandies(pipe.models["multiview_model"], pipe.models["delight_model"],
                                                       os.path.join(MODELS_DIR, "realesrgan"), DEVICE)
        _paint["pipe"] = pipe
    else:
        _paint_to(DEVICE)
    print(tr("[*] Modele de texture pret en", "[*] Texture model ready in") + f" {time.time() - t:.0f} s")
    _active["key"] = PAINT_KEY
    return _paint["pipe"]


def build_on_gpu(config, **kwargs):
    """Construit chaque reseau directement sur le GPU en fp16 : sur le processeur en fp32, c'etait le plus long du chargement."""
    if not issubclass(shape_pipelines.get_obj_from_str(config["target"]), torch.nn.Module):
        return _build(config, **kwargs)
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        with torch.device(DEVICE):
            return _build(config, **kwargs)
    finally:
        torch.set_default_dtype(before)


if AVEC_HUNYUAN:
    _build, shape_pipelines.instantiate_from_config = shape_pipelines.instantiate_from_config, build_on_gpu


def get_pipeline(key):
    """Renvoie le pipeline demande sur le GPU ; les autres restent en RAM."""
    if _active["key"] == key:
        return _cache[key]
    release_gpu()
    if key in _cache:
        t = time.time()
        _cache[key].to(DEVICE)
        _cache.move_to_end(key)
        print(f"[*] {key[1]} " + tr("remis sur le GPU en", "moved back to the GPU in") + f" {time.time() - t:.1f} s")
    else:
        t = time.time()
        print(tr(f"[*] Chargement de {key[0]}/{key[1]} depuis {MODELS_DIR} (telechargement au premier usage)...",
                 f"[*] Loading {key[0]}/{key[1]} from {MODELS_DIR} (downloaded the first time)..."))
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            modeles.forme(key), subfolder=key[1], use_safetensors=True, device=DEVICE)
        pipe.enable_flashvdm()
        _cache[key] = pipe
        while len(_cache) > MAX_CACHED:
            _cache.popitem(last=False)
        print(tr("[*] Modele pret en", "[*] Model ready in") + f" {time.time() - t:.0f} s")
    _active["key"] = key
    return _cache[key]


def preprocess(views: dict, force_rembg: bool) -> dict:
    """Detoure les vues qui ne le sont pas deja, avec BiRefNet (licence MIT) dans ComfyUI. S'il manque ou echoue
    (VRAM prise par un jeu par exemple), u2net prend le relais."""
    todo = [k for k, v in views.items() if force_rembg or v.mode != "RGBA" or v.getextrema()[3][0] >= 250]
    cut = {}
    for name in ("birefnet", "u2net") if todo else ():
        session = None
        try:
            release_gpu()
            if name == "birefnet":
                cut = pixal3d.detoure({k: views[k] for k in todo})
            else:
                session = new_session(name, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                for k in todo:
                    cut[k] = remove(views[k].convert("RGB"), session=session, bgcolor=[255, 255, 255, 0])
            break
        except Exception as e:
            print(tr(f"[!] Detourage {name} en echec : ", f"[!] Background removal with {name} failed: ") + f"{type(e).__name__}: {str(e)[:200]}")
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
    """Precharge le modele rapide et fait une generation a vide (compile les noyaux CUDA). La fidelite maximale n'en a pas besoin."""
    if not AVEC_HUNYUAN:
        print(tr("[*] Logiciel pret", "[*] Photofacette is ready"))
        return
    try:
        with _lock:
            t = time.time()
            dummy = Image.open(os.path.join(chemins.HUNYUAN, "assets", "example_images",
                                            "004.png")).convert("RGBA")
            dummy = preprocess({"front": dummy}, True)["front"]
            pipe = get_pipeline(MODES[DEFAULT_MODE][0])
            with torch.inference_mode():
                pipe(image=dummy, num_inference_steps=8, octree_resolution=256, num_chunks=200000,
                     output_type="trimesh")
            print(tr("[*] Logiciel pret (prechauffe en", "[*] Photofacette is ready (warmed up in") + f" {time.time() - t:.0f} s)")
    except Exception as e:  # la prechauffe ne doit jamais empecher le lancement
        print(tr("[!] Prechauffe ignoree :", "[!] Warm-up skipped:"), e)


@torch.inference_mode()
@counted
def generate(image, left, back, right, force_rembg, mode, steps, guidance, octree, max_faces, seed,
             texture, delight, fmt, front_left=None, back_left=None, back_right=None, front_right=None, top=None, bottom=None,
             symmetry=True, details=1.25, cameras=None, polish=1., refine=True, print_height=100, print_machine="Filament",  # une cle de MACHINES
             progress=gr.Progress()):
    if image is None:
        raise gr.Error(tr("Ajoute d'abord une image (vue avant).", "Add a picture first (front view)."))
    if texture and DEVICE != "cuda":
        raise gr.Error(tr("Les textures demandent une carte graphique CUDA : decoche \"Textures\".",
                          "Textures need a CUDA graphics card: untick \"Textures\"."))
    times = {}
    t0 = t = time.time()
    progress(0.02, desc=tr("En attente du GPU / prechauffage", "Waiting for the GPU / warming up"))
    with _lock:
        progress(0.05, desc=tr("Suppression de l'arriere-plan", "Removing the background"))
        given = {"front": image, "left": left, "back": back, "right": right}
        if mode == FIDELITE:  # les autres modes ne connaissent que les 4 vues principales
            given.update(front_left=front_left, back_left=back_left, back_right=back_right, front_right=front_right,
                         top=top, bottom=bottom)
        unused = mode != FIDELITE and any(v is not None for v in (front_left, back_left, back_right, front_right, top, bottom))
        everything = preprocess({k: v for k, v in given.items() if v is not None}, force_rembg)
        views = {k: v for k, v in everything.items() if k in ("front", "left", "back", "right")}
        img, extra = views["front"], {k: v for k, v in views.items() if k != "front"}
        multiview = bool(extra)
        times[tr("fond", "background")] = time.time() - t; t = time.time()

        def shape(pipe, cond):
            return pipe(image=cond, num_inference_steps=int(steps), guidance_scale=float(guidance),
                        octree_resolution=int(octree), num_chunks=200000,
                        generator=torch.Generator(DEVICE).manual_seed(int(seed)),
                        output_type="trimesh")[0]

        def quick_shape():
            """Forme de Hunyuan3D-2 : les modes rapides, ou le secours si la fidelite maximale echoue."""
            t = time.time()
            progress(0.15, desc=tr("Chargement du modele", "Loading the model"))
            pipe = get_pipeline(MODES[mode][1 if multiview else 0])
            times[tr("modele", "model")] = time.time() - t; t = time.time()
            progress(0.3, desc=tr("Generation de la forme 3D", "Making the 3D shape"))
            result = shape(pipe, views if multiview else img)
            times["3D"] = time.time() - t
            return result

        mesh = None if mode == FIDELITE else quick_shape()

    faithful, faithful_error, polished, unpolished = None, "", "", None
    if mode == FIDELITE:
        t = time.time()
        try:
            with _lock:
                free_everything()
                faithful = os.path.join(tempfile.gettempdir(), f"photofacette_fidele_{os.getpid()}.glb")

                measured = fidelite.fabrique(everything, None, faithful, int(seed), faces=int(max_faces) or 400000,
                                             reglages={"symetrie": bool(symmetry), "details": float(details), "affinage": bool(refine)},
                                             appareils=liens.connus(everything, cameras),
                                             suivi=lambda part, texte: progress(0.1 + 0.85 * part, desc=texte))
                if polish > 0:
                    progress(0.96, desc=tr("Polissage", "Smoothing"))
                    try:  # une panne du polissage ne fait pas perdre le modele
                        smooth = faithful[:-4] + "_poli.glb"
                        strength = float(polish)
                        if measured.get("affinage", {}).get("garde"):  # surface deja propre : a pleine force, trous et rivets s'effacent
                            strength *= .25
                        polissage.polit(faithful, smooth, strength)
                        unpolished, faithful, polished = faithful, smooth, tr("\nPolissage : force", "\nSmoothing: strength") + f" {strength:g}"
                    except Exception as e:
                        traceback.print_exc()
                        polished = tr("\n[!] Polissage en echec, modele rendu sans polissage. Cause : ",
                                      "\n[!] Smoothing failed, the model is given without it. Cause: ") + str(e)[:200]
                    torch.cuda.empty_cache()
            print(tr("[*] Fidelite maximale :", "[*] Maximum fidelity:"), measured)
            mesh = trimesh.load(faithful, force="mesh", process=False)
            if not texture:
                mesh.visual = trimesh.visual.ColorVisuals()
        except Exception as e:
            traceback.print_exc()
            if faithful and os.path.exists(faithful):
                os.remove(faithful)
            if not AVEC_HUNYUAN:
                raise gr.Error(tr("La creation a echoue : ", "Could not make the model: ") + f"{type(e).__name__}: {e}"[:300])
            with _lock:  # on finit avec le mode "Qualite" plutot que de ne rien rendre
                mesh = quick_shape()
            faithful, faithful_error, unpolished = None, f"{type(e).__name__}: {e}", None
        times[tr("fidelite", "fidelity")] = time.time() - t

    if faithful is None:
        progress(0.5 if texture else 0.85, desc=tr("Nettoyage du maillage", "Cleaning the mesh"))
        mesh = degenerate(floater(mesh))
    # la texturation (depliage UV) est tres lente sur un maillage trop dense
    limit = int(max_faces) if max_faces else (TEXTURE_FACES if texture else 0)
    if faithful is None and limit and len(mesh.faces) > limit:
        progress(0.55 if texture else 0.9, desc=tr("Simplification du maillage", "Simplifying the mesh"))
        mesh = reducer(mesh, max_facenum=limit)

    tex_error = ""
    if texture and faithful is None:
        t = time.time()
        progress(0.6, desc=tr("Texturation (couleurs) - en attente du GPU", "Texturing (colours) - waiting for the GPU"))
        plain = mesh.copy()  # la texturation modifie le maillage : copie pour garder la forme si elle echoue
        try:
            with _lock:
                progress(0.62, desc=tr("Chargement du modele de texture (1re fois : telechargement)", "Loading the texture model (first time: download)"))
                paint = get_paint_pipeline()
                paint.models["delight_model"].enabled = bool(delight)
                progress(0.65, desc=tr("Texturation (couleurs)", "Texturing (colours)"))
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
        note = tr("\nOBJ : garde le dossier entier (.obj + .mtl + .png)", "\nOBJ: keep the whole folder (.obj + .mtl + .png)")
    elif texture and ext == "ply":  # PLY : texture convertie en couleurs par sommet
        colored = mesh.copy()
        colored.visual = mesh.visual.to_color()
        colored.export(out_path)
        note = tr("\nPLY : couleurs par sommet (moins fines que la texture du GLB)", "\nPLY: one colour per vertex (less fine than the GLB texture)")
    elif ext == "glb":
        write_glb(out_path)
    elif ext != "stl":
        mesh.export(out_path)
    preview = out_path
    if ext != "glb" and (texture or ext != "obj"):  # l'apercu ne lit que glb/obj (sans texture pour obj)
        preview = os.path.join(tempfile.gettempdir(), f"apercu_{stamp}.glb")
        write_glb(preview)
    if ext == "stl":  # une panne de la preparation ne fait pas perdre le modele
        progress(0.97, desc=tr("Preparation pour l'impression 3D", "Getting the model ready for 3D printing"))
        try:
            note = "\n" + impression.texte(impression.prepare(preview, out_path, float(print_height), MACHINES[print_machine]))
        except Exception as e:
            traceback.print_exc()
            mesh.export(out_path)
            note = tr("\n[!] Preparation pour l'impression en echec, STL brut. Cause : ",
                      "\n[!] Preparation for printing failed, this is the raw STL. Cause: ") + str(e)[:200]
        if texture:
            note += tr("\nSTL : ce format ne garde pas les couleurs (seulement la forme)", "\nSTL: this format has no colours (only the shape)")
    raw = preview if preview.endswith(".glb") else None  # ce que le bouton "Polir" reprendra
    if unpolished:
        if texture:
            raw = os.path.join(OUTPUT_DIR, f"modele_{stamp}_non_poli.glb")
            shutil.copyfile(unpolished, raw)
            polished += tr(" - version non polie gardee :", " - unsmoothed version kept:") + f" {raw}"
        os.remove(unpolished)
    times["export"] = time.time() - t

    others = [VIEW_NAMES[k] for k in (everything if faithful else views) if k != "front"]
    vues = tr("avant + ", "front + ") + ", ".join(others) if others else tr("avant seule", "front only")
    detail = " | ".join(f"{k} {v:.1f}s" for k, v in times.items())
    done = time.time() - t0
    info = tr(f"Termine en {done:.1f} s  ({detail})\n"
              f"Vues : {vues} - {len(mesh.vertices):,} sommets, {len(mesh.faces):,} triangles - textures : {'oui' if texture else 'non'}\n"
              f"Fichier : {out_path}{note}",
              f"Done in {done:.1f} s  ({detail})\n"
              f"Views: {vues} - {len(mesh.vertices):,} vertices, {len(mesh.faces):,} triangles - textures: {'yes' if texture else 'no'}\n"
              f"File: {out_path}{note}")
    if faithful:
        same = np.mean(list(measured["contours"].values()))
        info += tr(f"\nFidelite : contour identique a {same:.1%}, {measured['part_photo']:.0%} de la surface coloree directement avec "
                   f"{'tes images' if others else 'ton image'}",
                   f"\nFidelity: outline {same:.1%} identical, {measured['part_photo']:.0%} of the surface coloured directly from "
                   f"{'your pictures' if others else 'your picture'}")
        if measured.get("appareils_connus"):
            info += tr("\nPhotos prises par l'appli : positions exactes utilisees", "\nPhotos taken by the app: exact positions used")
        if measured.get("vues_ignorees"):
            info += (tr("\n[!] Vues non utilisees, leur contour ne correspond pas a l'objet : ",
                        "\n[!] Views not used, their outline does not match the object: ")
                     + ", ".join(VIEW_NAMES[k] for k in measured["vues_ignorees"]))
        if measured.get("cotes_echanges"):
            info += tr("\nLes vues gauche et droite etaient inversees : corrige automatiquement",
                       "\nThe left and right views were swapped: fixed automatically")
        refined = measured.get("affinage")
        if refined and refined["garde"]:
            info += tr(f"\nRelief refait par Direct3D-V3 en {refined['secondes']} s, d'apres {len(refined['vues'])} image(s)",
                       f"\nRelief redone by Direct3D-V3 in {refined['secondes']} s, from {len(refined['vues'])} picture(s)")
        elif refined:
            info += (tr("\n[!] Relief de Direct3D-V3 ecarte : ", "\n[!] Relief from Direct3D-V3 rejected: ")
                     + (refined.get("erreur") or tr("il s'eloignait du contour des images", "it moved away from the outline of the pictures"))
                     + tr(". Le modele d'avant est garde", ". The previous model is kept"))
        info += polished
        os.remove(faithful)
    if unused:
        info += tr("\nLes diagonales, le dessus et le dessous ne servent qu'en mode Fidelite maximale : non utilises ici",
                   "\nDiagonal, top and bottom views only work in Maximum fidelity mode: not used here")
    if faithful_error:
        info += tr("\n[!] Fidelite maximale en echec, modele fait en mode Qualite. Cause : ",
                   "\n[!] Maximum fidelity failed, the model was made in Quality mode. Cause: ") + faithful_error[:300] + SEE_LOG
    if tex_error:
        info += (tr("\n[!] Textures en echec, modele exporte sans couleurs. Relance la generation pour reessayer. Cause : ",
                    "\n[!] Texturing failed, the model has no colours. Start again to retry. Cause: ") + tex_error[:300] + SEE_LOG)
    return img, preview, out_path, info, raw


@counted
def polish_model(other, force, last, progress=gr.Progress()):
    """Bouton "Polir" : le dernier modele genere, ou un autre fichier GLB. Ecrit un nouveau fichier, n'en modifie aucun."""
    source = other or last
    if not source or not os.path.exists(source):
        raise gr.Error(tr("Genere d'abord un modele, ou choisis un fichier GLB a polir.", "Make a model first, or choose a GLB file to smooth."))
    if not source.lower().endswith(".glb"):
        raise gr.Error(tr("Le polissage ne lit que les fichiers GLB.", "Smoothing only reads GLB files."))
    t0 = time.time()
    name = os.path.splitext(os.path.basename(source))[0].replace("_non_poli", "")
    out_path = os.path.join(OUTPUT_DIR, f"{name}_poli_{time.strftime('%Y%m%d_%H%M%S')}.glb")
    progress(0.1, desc=tr("En attente du GPU", "Waiting for the GPU"))
    with _lock:
        progress(0.3, desc=tr("Polissage", "Smoothing"))
        try:
            report = polissage.polit(source, out_path, float(force))
        except (ValueError, KeyError, IndexError) as e:
            raise gr.Error(tr("Ce fichier ne peut pas etre poli : ", "This file cannot be smoothed: ") + str(e))
        finally:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    done = time.time() - t0
    return out_path, out_path, tr(f"Poli en {done:.0f} s (force {force:g}) : {report}\nFichier : {out_path}",
                                  f"Smoothed in {done:.0f} s (strength {force:g}): {report}\nFile: {out_path}")


@counted
def print_model(other, height, machine, last, progress=gr.Progress()):
    """Bouton "Preparer pour l'impression" : le dernier modele genere, ou un autre fichier GLB. Ecrit un STL, ne modifie rien."""
    source = other or last
    if not source or not os.path.exists(source):
        raise gr.Error(tr("Genere d'abord un modele, ou choisis un fichier GLB a imprimer.", "Make a model first, or choose a GLB file to print."))
    if not source.lower().endswith(".glb"):
        raise gr.Error(tr("La preparation ne lit que les fichiers GLB.", "Only GLB files can be prepared."))
    t0 = time.time()
    name = os.path.splitext(os.path.basename(source))[0].replace("_non_poli", "")
    out_path = os.path.join(OUTPUT_DIR, f"{name}_impression_{time.strftime('%Y%m%d_%H%M%S')}.stl")
    try:
        report = impression.prepare(source, out_path, float(height), MACHINES[machine], suivi=lambda part, texte: progress(part, desc=texte))
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(tr("Ce fichier ne peut pas etre prepare : ", "This file cannot be prepared: ") + str(e)[:200])
    done = time.time() - t0
    return out_path, tr(f"Pret a imprimer en {done:.0f} s\n{impression.texte(report)}\nFichier : {out_path}",
                        f"Ready to print in {done:.0f} s\n{impression.texte(report)}\nFile: {out_path}")


SEE_LOG = tr("\n    (detail dans la fenetre noire, ou dans le journal de Photofacette.exe : donnees\\journal.txt)",
             "\n    (details in the black window, or in the log of Photofacette.exe: donnees\\journal.txt)")
VIEW_NAMES = {"front": tr("avant", "front"), "left": tr("gauche", "left"), "back": tr("arriere", "back"), "right": tr("droite", "right"),
              "front_left": tr("avant gauche", "front left"), "back_left": tr("arriere gauche", "back left"),
              "back_right": tr("arriere droite", "back right"), "front_right": tr("avant droite", "front right"),
              "top": tr("dessus", "top"), "bottom": tr("dessous", "bottom")}
# ce qui est affiche -> ce que le reste du code attend
MACHINES = {"Filament": "filament", tr("Resine", "Resin"): "resine"}
PHOTO_COUNTS = {tr("8 photos (tout autour)", "8 photos (all around)"): 8, tr("10 photos (+ dessus et dessous)", "10 photos (+ top and bottom)"): 10}
FRONTS = {tr("Automatique", "Automatic"): None, **{tr(f"Tourner de {a} deg", f"Turn by {a} deg"): a for a in (90, 180, 270)}, tr("Tel quel", "As it is"): 0}


def take_photos(link, front, number, progress=gr.Progress()):
    """Photographie le modele d'un lien Sketchfab ou d'un fichier 3D, et remplit les cases des vues."""
    try:
        progress(0.02, desc=tr("En attente du GPU", "Waiting for the GPU"))
        with _lock:
            release_gpu()
            photos, cameras = liens.captures(link, FRONTS[front], suivi=lambda part, texte: progress(part, desc=texte),
                                             nombre=PHOTO_COUNTS[number], note=lambda texte: gr.Info(texte, duration=20))
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(tr("Photos impossibles : ", "Could not take the photos: ") + str(e)[:300])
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
    css=".photofacette{display:flex;align-items:center;gap:16px;padding:8px 0 12px} .photofacette svg{height:56px;width:auto;flex:none} "
        ".photofacette h1{font-size:30px;line-height:1.1;margin:0;font-weight:600} .photofacette p{margin:4px 0 0;opacity:.8}",
    head='<meta name="theme-color" content="#101b33">', favicon_path=os.path.join(ROOT, "application", "logo.png"))


def busy() -> bool:
    """Une creation tourne-t-elle ? Demande par Photofacette.exe avant de tout arreter."""
    return bool(_tasks)


# rappel affiche seulement si les modes rapides sont la
HUNYUAN_FR = ("<p>Modes rapides : la licence de Hunyuan3D-2 (Tencent) exclut l'Union europeenne, le Royaume-Uni et la Coree du Sud. "
              "Projet independant, sans lien avec Tencent.</p>") if AVEC_HUNYUAN else ""
HUNYUAN_EN = ("<p>Quick modes: the licence of Hunyuan3D-2 (Tencent) excludes the European Union, the United Kingdom and South Korea. "
              "Independent project, not affiliated with Tencent.</p>") if AVEC_HUNYUAN else ""

with gr.Blocks(title="Photofacette") as demo:
    with open(os.path.join(ROOT, "application", "marque.svg"), encoding="utf-8") as mark:
        gr.HTML(f'<div class="photofacette">{mark.read()}<div><h1>Photofacette</h1>'
                + tr("<p>Tes photos deviennent un modele 3D, gratuitement et sur ton PC. "
                     "Pour un bon resultat : un seul objet entier, bien eclaire, sur un fond simple.</p>"
                     + HUNYUAN_FR,
                     "<p>Your photos become a 3D model, for free and on your own PC. "
                     "For a good result: one whole object, well lit, on a plain background.</p>"
                     + HUNYUAN_EN) + "</div></div>")
    gr.api(busy, api_name="occupe", queue=False)
    with gr.Row():
        with gr.Column():
            gr.Markdown(tr("**Deux facons de donner les photos** : 8 ou 10 prises toutes seules a partir d'un lien, "
                           "ou 4 que tu mets toi-meme (avant, gauche, arriere, droite).",
                           "**Two ways to give the photos**: 8 or 10 taken automatically from a link, "
                           "or 4 that you add yourself (front, left, back, right)."))
            with gr.Accordion(tr("Avec un lien : 8 ou 10 photos automatiques", "With a link: 8 or 10 automatic photos"), open=True):
                gr.Markdown(tr("Colle un lien **Sketchfab**, ou le chemin d'un fichier 3D de ton PC (GLB, OBJ, FBX, STL, PLY) : l'appli prend "
                               "les photos et remplit les cases ci-dessous. Environ 1 minute, gratuit et sans compte. "
                               "Les oeuvres privees, reservees ou marquees « NoAI » par leur auteur sont refusees. Pour un fichier, "
                               "il te faut l'accord de l'auteur.",
                               "Paste a **Sketchfab** link, or the path of a 3D file on your PC (GLB, OBJ, FBX, STL, PLY): the app takes "
                               "the photos and fills the boxes below. About 1 minute, free, no account needed. "
                               "Works that are private, reserved or marked \"NoAI\" by their author are refused. For a file, "
                               "you need the author's permission."))
                link = gr.Textbox(label=tr("Lien ou fichier", "Link or file"), placeholder="https://sketchfab.com/3d-models/...")
                photo_number = gr.Radio(list(PHOTO_COUNTS), value=list(PHOTO_COUNTS)[-1], label=tr("Nombre de photos", "Number of photos"),
                                        info=tr("8 : presque aussi fidele, un peu plus rapide. 10 : si le dessus ou le dessous compte.",
                                                "8: almost as faithful, a little faster. 10: if the top or the bottom matters."))
                with gr.Row():
                    front_side = gr.Dropdown(list(FRONTS), value=list(FRONTS)[0], label=tr("Cote pris comme face avant", "Side used as the front"),
                                             info=tr("A changer si la vue avant n'est pas la bonne.", "Change it if the front view is wrong."))
                    photo_btn = gr.Button(tr("Prendre les photos", "Take the photos"))
            gr.Markdown(tr("**A la main : 4 photos**", "**By hand: 4 photos**"))
            inp = gr.Image(label=tr("Vue AVANT (obligatoire)", "FRONT view (required)"), type="pil", image_mode="RGBA", format="png",
                           sources=["upload", "clipboard"])
            with gr.Accordion(tr("Gauche, arriere, droite - pour un arriere fidele", "Left, back, right - for a faithful back"), open=True):
                gr.Markdown(tr("Ajoute des photos du **meme objet**, tourne d'un quart de tour a chaque fois. **Case Gauche** : sur la "
                               "photo, l'avant de l'objet (la tete d'un animal) est a gauche. **Case Droite** : il est a droite.",
                               "Add photos of the **same object**, a quarter turn apart. **Left box**: in the photo, the front of the "
                               "object (the head of an animal) points to the left. **Right box**: it points to the right."))
                with gr.Row():
                    v_left = gr.Image(label=tr("Gauche (avant a gauche)", "Left (front to the left)"), type="pil", image_mode="RGBA", format="png",
                                      sources=["upload", "clipboard"], height=215)
                    v_back = gr.Image(label=tr("ARRIERE", "BACK"), type="pil", image_mode="RGBA", format="png",
                                      sources=["upload", "clipboard"], height=215)
                    v_right = gr.Image(label=tr("Droite (avant a droite)", "Right (front to the right)"), type="pil", image_mode="RGBA", format="png",
                                       sources=["upload", "clipboard"], height=215)
            more = []
            with gr.Accordion(tr("Diagonales, dessus, dessous (Fidelite maximale) - remplies par le lien, facultatif a la main",
                                 "Diagonals, top, bottom (Maximum fidelity) - filled by the link, optional by hand"), open=False,
                              visible=FIDELITE in MODES):
                gr.Markdown(tr("Elles precisent les zones que les 4 vues montrent mal. Meme objet, meme pose, meme eclairage. "
                               "Tourne l'objet dans le meme sens que pour les vues ci-dessus : 45, 135, 225 et 315 deg.",
                               "They help with the areas that the 4 views do not show well. Same object, same pose, same light. "
                               "Turn the object the same way as for the views above: 45, 135, 225 and 315 deg."))
                for row in (("front_left", "back_left", "back_right"), ("front_right", "top", "bottom")):
                    with gr.Row():
                        for k in row:
                            more.append(gr.Image(label=VIEW_NAMES[k].capitalize(), type="pil", image_mode="RGBA", format="png",
                                                 sources=["upload", "clipboard"], height=215))
            mode = gr.Radio(list(MODES), value=DEFAULT_MODE, label="Mode", visible=len(MODES) > 1,
                            info=tr("Fidelite maximale : le modele est sculpte puis colore pour coller a ton image. Plus long. "
                                    "Les autres modes donnent un apercu rapide.",
                                    "Maximum fidelity: the model is sculpted, then coloured, to match your picture. Slower. "
                                    "The other modes give a quick preview.") if FIDELITE in MODES else None)
            texture = gr.Checkbox(value=True, label=tr("Textures (couleurs de l'objet)", "Textures (colours of the object)"),
                                  info=tr("Ajoute du temps de calcul ; la 1re fois, telecharge le modele de texture (~15 Go).",
                                          "Takes longer; the first time, downloads the texture model (~15 GB).") if AVEC_HUNYUAN else None)
            with gr.Accordion(tr("Options avancees", "Advanced options"), open=False):
                rm_bg = gr.Checkbox(label=tr("Forcer la suppression de l'arriere-plan (sinon : automatique si l'image n'est pas deja detouree)",
                                             "Always remove the background (otherwise: only if the picture still has one)"), value=False)
                steps = gr.Slider(1, 100, value=MODES[DEFAULT_MODE][2], step=1, visible=AVEC_HUNYUAN, label=tr("Etapes de generation", "Generation steps"))
                guidance = gr.Slider(1, 15, value=5.0, step=0.5, visible=AVEC_HUNYUAN, label=tr("Fidelite a l'image (guidance)", "Faithfulness to the picture (guidance)"))
                octree = gr.Slider(256, 512, value=384, step=64, visible=AVEC_HUNYUAN,
                                   label=tr("Resolution du maillage (plus haut = plus de details)", "Mesh resolution (higher = more details)"))
                max_faces = gr.Slider(0, 400000, value=0, step=10000,
                                      label=tr("Limite de triangles (0 = automatique : 400 000 en fidelite maximale, "
                                               "100 000 avec textures, sinon aucune)",
                                               "Triangle limit (0 = automatic: 400,000 in maximum fidelity, "
                                               "100,000 with textures, otherwise none)"))
                seed = gr.Number(value=1234, precision=0, label=tr("Graine (change-la pour une autre variante)", "Seed (change it for another variant)"))
                delight = gr.Checkbox(value=False, visible=AVEC_HUNYUAN, label=tr("Retirer les reflets et ombres de l'image", "Remove highlights and shadows from the picture"),
                                      info=tr("Couleurs neutres, a re-eclairer dans un jeu. Efface le metal et les details fins. "
                                              "Sans effet en fidelite maximale.",
                                              "Neutral colours, to be lit again in a game. Erases metal and fine details. "
                                              "No effect in maximum fidelity."))
                symmetry = gr.Checkbox(value=True, visible=FIDELITE in MODES,
                                       label=tr("Symetrie gauche-droite (fidelite maximale)", "Left-right symmetry (maximum fidelity)"),
                                       info=tr("Seulement si l'objet est symetrique, et seulement la ou les deux cotes se "
                                               "ressemblent : une epee ou un sac d'un seul cote n'est pas touche.",
                                               "Only if the object is symmetrical, and only where both sides look alike: "
                                               "a sword or a bag on one side is left alone."))
                details = gr.Slider(0, 2, value=1.25, step=0.25, visible=FIDELITE in MODES,
                                    label=tr("Details sculptes d'apres l'image (fidelite maximale, 0 = aucun)",
                                             "Details carved from the picture (maximum fidelity, 0 = none)"))
                polish = gr.Slider(0, 2, value=1, step=0.25, visible=FIDELITE in MODES,
                                   label=tr("Polissage (fidelite maximale, 0 = aucun)", "Smoothing (maximum fidelity, 0 = none)"),
                                   info=tr("Enleve le grain et les micro-bosses, garde les rivets, les trous et les aretes. "
                                           "La version non polie est gardee a cote.",
                                           "Removes grain and tiny bumps, keeps rivets, holes and edges. "
                                           "The unsmoothed version is kept next to it."))
                refine = gr.Checkbox(value=not affinage.manque(), interactive=not affinage.manque(), visible=FIDELITE in MODES,
                                     label=tr("Relief refait par Direct3D-V3 (fidelite maximale, + 3 a 10 min)",
                                              "Relief redone by Direct3D-V3 (maximum fidelity, + 3 to 10 min)"),
                                     info=tr("Trous, rivets et bords plus nets. Sert a partir de deux images ; plus il y a de vues droites "
                                             "(avant, arriere, cotes, dessus), plus c'est fidele.",
                                             "Sharper holes, rivets and edges. Works from two pictures up; the more straight views "
                                             "(front, back, sides, top), the more faithful it is.") if not affinage.manque() else
                                          tr("Indisponible : ", "Unavailable: ") + affinage.manque())
            fmt = gr.Radio(["GLB", "OBJ", "STL", "PLY"], value="GLB", label=tr("Format d'export", "Export format"),
                           info=tr("STL = impression 3D (piece etanche, reglages a droite) ; GLB/OBJ = Blender, Unity, etc.",
                                   "STL = 3D printing (watertight part, settings on the right); GLB/OBJ = Blender, Unity, etc."))
            btn = gr.Button(tr("Generer le modele 3D", "Make the 3D model"), variant="primary")
        with gr.Column():
            processed_img = gr.Image(label=tr("Image pretraitee", "Picture without its background"), interactive=False, height=220)
            viewer = gr.Model3D(label=tr("Apercu 3D (clic + glisser pour tourner)", "3D preview (click and drag to turn)"),
                                clear_color=[0.15, 0.15, 0.15, 1.0], height=450)
            dl = gr.File(label=tr("Telecharger le modele", "Download the model"))
            info = gr.Textbox(label=tr("Infos", "Details"), lines=3)
            with gr.Accordion(tr("Polir un modele (grain, micro-bosses)", "Smooth a model (grain, tiny bumps)"), open=False):
                gr.Markdown(tr("Polit le dernier modele genere, ou un autre fichier GLB. Un **nouveau fichier** est cree : "
                               "l'original n'est pas modifie. Quelques secondes suffisent, essaie plusieurs forces.",
                               "Smooths the last model you made, or another GLB file. A **new file** is created: "
                               "the original is not changed. It only takes a few seconds, so try several strengths."))
                other = gr.File(label=tr("Autre modele GLB (facultatif)", "Another GLB model (optional)"), file_types=[".glb"], height=100)
                force = gr.Slider(0.25, 2, value=1, step=0.25, label=tr("Force (1 = normal ; 2 efface aussi des petits details)",
                                                                       "Strength (1 = normal; 2 also erases small details)"))
                polish_btn = gr.Button(tr("Polir", "Smooth"))
            with gr.Accordion(tr("Imprimer en 3D", "3D printing"), open=False):
                gr.Markdown(tr("Cree un fichier STL pret pour le logiciel de ton imprimante : etanche, plein, parois trop fines epaissies, "
                               "dessous aplati. Sans couleurs. **1 a 3 minutes** ; l'original n'est pas modifie.",
                               "Makes an STL file ready for your printer's software: watertight, solid, thin walls thickened, "
                               "flat bottom. No colours. **1 to 3 minutes**; the original is not changed."))
                print_other = gr.File(label=tr("Autre modele GLB (facultatif)", "Another GLB model (optional)"), file_types=[".glb"], height=100)
                print_height = gr.Slider(20, 300, value=100, step=5, label=tr("Hauteur de la piece (mm)", "Height of the part (mm)"))
                print_machine = gr.Radio(list(MACHINES), value="Filament", label=tr("Type d'imprimante", "Type of printer"),
                                         info=tr("Epaisseur minimale : 0,8 mm en filament, 0,5 mm en resine",
                                                 "Minimum thickness: 0.8 mm for filament, 0.5 mm for resin"))
                print_btn = gr.Button(tr("Preparer pour l'impression", "Prepare for printing"))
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
        gr.Examples([os.path.join(ex_dir, f) for f in files[:12]], inputs=inp, label=tr("Exemples", "Examples"))

if __name__ == "__main__":
    print(tr("[*] Modeles stockes dans :", "[*] Models stored in:"), MODELS_DIR)
    threading.Thread(target=warmup, daemon=True).start()
    demo.queue(default_concurrency_limit=1).launch(inbrowser="PHOTOFACETTE_FENETRE" not in os.environ, server_name="127.0.0.1", **HABILLAGE)
