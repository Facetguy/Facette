"""Lire et ecrire un maillage au format .npz (points, faces), pour l'etape du relief (affinage.py)."""
import numpy as np
import torch
from comfy_api.latest import Types
from comfy_extras.nodes_save_3d import get_mesh_batch_item


class LisMaillage:
    INPUT_TYPES = classmethod(lambda c: {"required": {"chemin": ("STRING", {"default": ""})}})
    RETURN_TYPES, FUNCTION, CATEGORY = ("MESH",), "lis", "photofacette"

    def lis(self, chemin):
        z = np.load(chemin)
        return (Types.MESH(vertices=torch.from_numpy(z["points"].astype(np.float32))[None], faces=torch.from_numpy(z["faces"].astype(np.int64))[None]),)


class EcrisMaillage:
    INPUT_TYPES = classmethod(lambda c: {"required": {"maillage": ("MESH",), "chemin": ("STRING", {"default": ""})}})
    RETURN_TYPES, FUNCTION, CATEGORY, OUTPUT_NODE = (), "ecris", "photofacette", True

    def ecris(self, maillage, chemin):
        p, f = get_mesh_batch_item(maillage, 0)[:2]
        plus = {} if maillage.uvs is None else {"uv": maillage.uvs[0][:len(p)].cpu().numpy().astype(np.float32)}
        np.savez(chemin, points=p.cpu().numpy().astype(np.float32), faces=f.cpu().numpy().astype(np.int32), **plus)
        return {"ui": {"triangles": [int(len(f))]}}
