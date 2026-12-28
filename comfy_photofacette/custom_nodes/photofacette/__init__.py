"""Noeuds ComfyUI de l'appli Photofacette (charges par pixal3d.py, jamais dans le ComfyUI de l'utilisateur)."""
import copy
import json
import math
import os

import comfy.model_management as mm
import folder_paths
import numpy as np
import torch
from comfy_api.latest._util.geometry_types import MESH
from comfy_extras.mesh3d.postprocess.remesh import remesh_narrow_band_dc
from comfy_extras import nodes_trellis2

from .fentes import comble, lis_vues
from .lissage import lisse
from .maillages import EcrisMaillage, LisMaillage
from .miettes import trie
from .plein import noyau

NOMS = ("front", "left", "back", "right", "front_left", "back_left", "back_right", "front_right", "top", "bottom")  # cf. cameras.py


class Details:
    """Les details fins des images, calcules vue par vue quand une etape les demande. ComfyUI les prepare tous d'avance et les garde :
    3 Go par vue, dont les deux tiers ne servent qu'aux couleurs. Memes calculs, donc meme resultat."""

    def __init__(self, calcul, naf, grille, images, taille, cible, vues=slice(None)):
        self.tout, self.vues = (calcul, naf, grille, images, taille, cible), vues

    def __getitem__(self, vues):
        return Details(*self.tout, vues)

    def to(self, appareil):
        calcul, naf, grille, images, taille, cible = self.tout
        return calcul(naf, grille[self.vues], images[self.vues], taille, cible, appareil, mm.get_torch_device())


class PhotofacetteCameras:
    """Conditionnement de Pixal3D avec une camera libre par vue (position et champ), au lieu du banc fixe a 90 degres."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_vision_model": ("CLIP_VISION",), "cameras": ("STRING", {"multiline": True})},
                "optional": {n: ("IMAGE",) for n in NOMS}}

    RETURN_TYPES, RETURN_NAMES = ("CONDITIONING", "CONDITIONING"), ("positive", "negative")
    FUNCTION, CATEGORY = "execute", "photofacette"

    def execute(self, clip_vision_model, cameras, **vues):
        cams = json.loads(cameras)
        ordre = [n for n in NOMS if vues.get(n) is not None]
        images = torch.cat([vues[n][:1, ..., :3] for n in ordre])
        if images.shape[1:3] != (1024, 1024):
            raise ValueError(f"vues de 1024 x 1024 attendues, recu {tuple(images.shape[1:3])}")
        c2w = torch.tensor([cams[n]["c2w"] for n in ordre], dtype=torch.float32)
        fov = torch.tensor([math.radians(cams[n]["fov"]) for n in ordre], dtype=torch.float32)
        calcul = nodes_trellis2._naf_upsample
        nodes_trellis2._naf_upsample = lambda naf, grille, vignettes, taille, cible, *_: Details(calcul, naf, grille, vignettes, taille, cible)
        try:
            return tuple(nodes_trellis2._build_pixal3d_conditioning(clip_vision_model, images, c2w, fov, torch.ones(1), num_views=len(ordre)).result)
        finally:
            nodes_trellis2._naf_upsample = calcul


class PhotofacetteLissage:
    """Efface les facettes parasites en gardant les vrais details (voir lissage.py)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",),
                             "sigma": ("FLOAT", {"default": .012, "min": .001, "max": .1, "step": .001}),
                             "bas": ("FLOAT", {"default": 7., "min": 0., "max": 90.}),
                             "haut": ("FLOAT", {"default": 14., "min": 0., "max": 90.})}}

    RETURN_TYPES, FUNCTION, CATEGORY = ("MESH",), "execute", "photofacette"

    def execute(self, mesh, sigma, bas, haut):
        gpu = mm.get_torch_device()
        mm.free_memory(3 * 1024 ** 3, gpu)
        v, _ = lisse(mesh.vertices[0].to(gpu), mesh.faces[0].to(gpu), sigma, bas, haut)
        m = copy.copy(mesh)
        m.vertices, m.normals = v.to(mesh.vertices)[None], None
        return (m,)


class PhotofacettePlein:
    """Repare une sculpture creuse ou fendue : un noyau plein (voir plein.py) et de quoi combler les fentes que les photos ne montrent
    pas (voir fentes.py) y sont glisses, et RemeshMesh soude le tout."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "reference": ("STRING", {"default": "reference.npz"}),
                             "photos": ("STRING", {"default": "photos.npz"})}}

    RETURN_TYPES, FUNCTION, CATEGORY = ("MESH",), "execute", "photofacette"

    def execute(self, mesh, reference, photos):
        reference, photos = (os.path.join(folder_paths.get_input_directory(), os.path.basename(f)) for f in (reference, photos))
        gpu = mm.get_torch_device()
        mm.free_memory(6 * 1024 ** 3, gpu)
        v, f = mesh.vertices[0].float().to(gpu), mesh.faces[0].long().to(gpu)

        def emballe(n):
            return remesh_narrow_band_dc(v, f, resolution=n, qef=False, sign_mode="solid", fill=1.5, drop_small_components=.01,
                                         drop_inverted_components=False, drop_enclosed_components=False, scale=(n + 3) / n,
                                         center=torch.zeros(3, device=gpu))[:2]

        ajouts = []
        if os.path.exists(reference):  # absente si elle est trop differente de la sculpture
            with np.load(reference) as z:
                ref = torch.tensor(z["v"], dtype=torch.float32, device=gpu), torch.tensor(z["f"], dtype=torch.int64, device=gpu)
            ajouts.append(noyau(emballe(256), ref))
        if os.path.exists(photos):
            try:
                ajouts.append(comble(emballe(512), lis_vues(photos)))
            except torch.cuda.OutOfMemoryError:  # une finition : sans elle le modele reste bon
                print("[fentes] pas assez de memoire graphique, etape sautee")
            torch.cuda.empty_cache()
        sommets, faces = mesh.vertices[0], mesh.faces[0]
        for a in ajouts:
            if a is not None:
                faces = torch.cat([faces, (a[1] + len(sommets)).to(faces)])
                sommets = torch.cat([sommets, a[0].to(sommets)])
        return (MESH(sommets[None], faces[None]),)


class PhotofacetteMiettes:
    """Jette les petits morceaux detaches, sauf ceux que les photos confirment (voir miettes.py)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "photos": ("STRING", {"default": "photos.npz"})}}

    RETURN_TYPES, FUNCTION, CATEGORY = ("MESH",), "execute", "photofacette"

    def execute(self, mesh, photos):
        photos = os.path.join(folder_paths.get_input_directory(), os.path.basename(photos))
        gpu = mm.get_torch_device()
        mm.free_memory(2 * 1024 ** 3, gpu)
        v, f = mesh.vertices[0].float().to(gpu), mesh.faces[0].long().to(gpu)
        f = f[trie(v, f, lis_vues(photos) if os.path.exists(photos) else {})]
        sert, f = torch.unique(f, return_inverse=True)  # sans les sommets des morceaux jetes
        m = copy.copy(mesh)
        m.vertices, m.faces, m.normals = mesh.vertices[:, sert.to(mesh.vertices.device)], f.to(mesh.faces)[None], None
        if m.vertex_colors is not None:
            m.vertex_colors = m.vertex_colors[:, sert.to(m.vertex_colors.device)]
        return (m,)


class PhotofacetteProfondeur:
    """Enregistre la profondeur estimee par MoGe telle quelle (le noeud officiel la reduit a une image 8 bits)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"moge_geometry": ("MOGE_GEOMETRY",), "nom": ("STRING", {"default": "profondeur"})}}

    RETURN_TYPES, FUNCTION, CATEGORY, OUTPUT_NODE = (), "execute", "photofacette", True

    def execute(self, moge_geometry, nom):
        np.save(os.path.join(folder_paths.get_output_directory(), os.path.basename(nom) + ".npy"),
                moge_geometry["depth"][0].float().cpu().numpy())
        return {}


NODE_CLASS_MAPPINGS = {"PhotofacetteCameras": PhotofacetteCameras, "PhotofacetteLissage": PhotofacetteLissage, "PhotofacetteMiettes": PhotofacetteMiettes, "PhotofacettePlein": PhotofacettePlein,
                       "PhotofacetteProfondeur": PhotofacetteProfondeur, "LisMaillage": LisMaillage, "EcrisMaillage": EcrisMaillage}
