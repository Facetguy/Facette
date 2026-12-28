"""Lance par liens.py dans Blender : photographie un fichier 3D sous plusieurs angles, sur fond transparent."""
import glob
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

chemin, sortie, angles, champ, taille, rempli = sys.argv[sys.argv.index("--") + 1:]
angles, champ, taille, rempli = json.loads(angles), math.radians(float(champ)), int(taille), float(rempli)

bpy.ops.wm.read_factory_settings(use_empty=True)
ext = os.path.splitext(chemin)[1].lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=chemin)
else:
    {".obj": bpy.ops.wm.obj_import, ".fbx": bpy.ops.import_scene.fbx, ".stl": bpy.ops.wm.stl_import, ".ply": bpy.ops.wm.ply_import}[ext](filepath=chemin)
sc = bpy.context.scene
sc.frame_set(sc.frame_start)
bpy.context.view_layer.update()

graphe, points = bpy.context.evaluated_depsgraph_get(), []
for o in sc.objects:
    if o.type == "MESH" and o.visible_get():
        e = o.evaluated_get(graphe)
        m = e.to_mesh()
        v = np.empty(len(m.vertices) * 3)
        m.vertices.foreach_get("co", v)
        M = np.array(e.matrix_world)
        points.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        e.to_mesh_clear()
P = np.concatenate(points)
centre, grand = (P.min(0) + P.max(0)) / 2, float((P.max(0) - P.min(0)).max())
P = P[:: max(1, len(P) // 50000)] - centre

monde = bpy.data.worlds.new("monde")
sc.world = monde
monde.use_nodes = True
ciel = monde.node_tree.nodes.new("ShaderNodeTexEnvironment")
ciel.image = bpy.data.images.load([f for f in glob.glob(bpy.utils.resource_path("LOCAL") + "/datafiles/studiolights/world/*.exr")
                                   if f.endswith("studio.exr")][0])
gris = monde.node_tree.nodes.new("ShaderNodeRGBToBW")  # ce ciel est verdatre : son reflet teintait les objets brillants
monde.node_tree.links.new(ciel.outputs[0], gris.inputs[0])
monde.node_tree.links.new(gris.outputs[0], monde.node_tree.nodes["Background"].inputs[0])
for nom, force, place in (("cle", 40, (-1.6, -2.2, 2.6)), ("contre", 34, (1.8, 2.4, 2.4)), ("dessous", 20, (0, 0, -3))):
    lampe = bpy.data.lights.new(nom, "AREA")
    lampe.energy, lampe.size = force * grand ** 2, 2 * grand
    o = bpy.data.objects.new(nom, lampe)
    sc.collection.objects.link(o)
    o.location = Vector(centre) + Vector(place) * grand
    o.rotation_euler = (-Vector(place)).to_track_quat("-Z", "Y").to_euler()

r = sc.render
r.engine = "CYCLES"
pref = bpy.context.preferences.addons["cycles"].preferences
for genre in ("OPTIX", "CUDA"):  # carte graphique si possible, sinon processeur
    try:
        pref.compute_device_type = genre
        pref.get_devices()
        cartes = [d for d in pref.devices if d.type == genre]
    except Exception:
        cartes = []
    if cartes:
        for d in pref.devices:
            d.use = d.type == genre
        sc.cycles.device = "GPU"
        break
sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = 48, True, 4
r.film_transparent, r.use_persistent_data = True, True
r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
r.resolution_x = r.resolution_y = taille
sc.view_settings.view_transform = "Standard"

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam


def axes(az, el):
    a, e = math.radians(az), math.radians(el)
    arriere = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    droite = np.array([math.cos(a), math.sin(a), 0.])
    return np.stack([droite, np.cross(arriere, droite), arriere], 1)


# meme distance pour toutes les vues : la plus petite qui montre l'objet entier partout
t, distance = math.tan(champ / 2) * rempli, 0.
for az, el in angles.values():
    q = P @ axes(az, el)
    distance = max(distance, float((np.abs(q[:, :2]).max(1) / t + q[:, 2]).max()))
cam.data.clip_start, cam.data.clip_end = distance / 200, distance * 20
cadrage = {}
for nom, (az, el) in angles.items():
    M = np.eye(4)
    M[:3, :3] = axes(az, el)
    # sans s'approcher, l'appareil se decale et resserre son ouverture jusqu'a ce que l'objet remplisse la photo
    q, decale = P @ M[:3, :3], np.zeros(2)
    for _ in range(4):
        x = (q[:, :2] - decale) / (distance - q[:, 2:])
        bas, haut = x.min(0), x.max(0)
        decale += (bas + haut) / 2 * distance
    ouvert = float(np.degrees(2 * np.arctan((haut - bas).max() / 2 / rempli)))
    cadrage[nom] = [distance, decale.tolist(), ouvert]
    M[:3, 3] = centre + M[:3, :3] @ [*decale, distance]
    cam.data.angle = math.radians(ouvert)
    cam.matrix_world = Matrix(M.tolist())
    r.filepath = os.path.join(sortie, nom + ".png")
    bpy.ops.render.render(write_still=True)
with open(os.path.join(sortie, "cadrage.json"), "w", encoding="utf-8") as f:
    json.dump(cadrage, f)
