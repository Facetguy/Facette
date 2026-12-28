<p align="center"><img src="application/logo.svg" width="120" alt="Logo de Photofacette"></p>

# Photofacette

Transforme les photos d'un objet en modèle 3D, sur ton PC Windows. Tes photos ne sont envoyées nulle part.

[English version](README.md)

Jusqu'à la version 1.0.1, Photofacette s'appelait Facette.

## À qui s'adresse cette version publique

**Cette version s'adresse au reste du monde : hors Union européenne, Royaume-Uni et Corée du Sud.**

Photofacette s'appuie sur **Hunyuan3D-2** de Tencent, qui n'est **pas fourni** ici. Sa licence dit qu'elle ne s'applique pas dans l'Union européenne, au Royaume-Uni et en Corée du Sud, et elle interdit d'y utiliser l'outil ou d'y montrer ce qu'il produit. Si tu es dans un de ces endroits, cette licence ne te donne aucun droit d'utiliser Hunyuan3D-2 : n'installe donc pas Photofacette avec.

Partout ailleurs, Hunyuan3D-2 est téléchargé sur ton PC directement depuis la page de Tencent, une fois que tu as accepté [sa licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE), qui contient aussi des règles d'utilisation.

Photofacette est un projet indépendant. Tencent n'y est pas lié, ne le soutient pas et ne le recommande pas.

## Ce que fait Photofacette

- Fabrique un modèle 3D en couleur à partir de 1 à 10 photos du même objet (GLB, OBJ ou STL).
- Prend 8 ou 10 photos toute seule, à partir d'un fichier 3D ou du lien d'un modèle Sketchfab sous licence libre.
- Polit un modèle terminé et le prépare pour l'impression 3D.

L'interface est en français et en anglais.

## Les œuvres des autres

Un lien Sketchfab n'est accepté que si l'œuvre est publique **et** sous une licence qui permet de l'adapter (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA). Photofacette refuse :

- les œuvres privées ou supprimées ;
- les œuvres marquées « NoAI » par leur auteur ;
- les œuvres sans licence libre, « pas de modification » ou vendues en boutique ;
- toute œuvre dont les droits ne peuvent pas être vérifiés, par exemple si Sketchfab ne répond pas.

Photofacette affiche ensuite le crédit à donner à l'auteur. Pour un fichier de ton PC, elle ne peut rien vérifier : n'utilise que tes propres œuvres, ou celles dont l'auteur est d'accord.

## Ce qu'il faut

- Windows 11.
- Une carte graphique NVIDIA avec un pilote récent (580 ou plus). Photofacette n'a été essayée que sur une RTX 5070 de 12 Go, avec 32 Go de mémoire.
- De 45 à 70 Go libres sur le disque, surtout pour les modèles d'IA.
- Chrome ou Edge pour les liens Sketchfab, [Blender](https://www.blender.org/download/) pour photographier un fichier 3D.

## Installation

1. Télécharge `Photofacette-Setup.exe` dans la [dernière version](https://github.com/Facetguy/Photofacette/releases/latest).
2. Lance-le, choisis un dossier, lis les licences, puis clique sur Installer. Pas besoin d'être administrateur.
3. Patiente : il télécharge de 15 à 40 Go selon ce que tu coches. S'il est interrompu, relance-le : il reprend où il en était.

L'installateur n'est pas signé : Windows peut donc afficher un écran bleu « Windows a protégé votre ordinateur ». La page de la version donne l'empreinte SHA-256 du fichier. Vérifie que la tienne est la même avant de choisir « Informations complémentaires », puis « Exécuter quand même ».

Tout va dans le dossier que tu as choisi. Pour enlever Photofacette, passe par Paramètres de Windows > Applications : tes modèles 3D, dans le dossier `sorties`, sont gardés.

### Langue

Photofacette utilise la langue choisie dans l'installateur. Pour en changer, écris `fr` ou `en` dans `langue.txt`, dans le dossier de Photofacette, puis relance Photofacette.

### Installation à la main

Les commandes à copier sont dans la [version anglaise](README.md#install-by-hand).

## Crédits et licences

Le code de Photofacette est sous [GNU GPL v3](LICENSE). Les outils et les poids utilisés ne sont pas fournis ; chacun garde sa propre licence. La liste complète est dans la [version anglaise](README.md#credits-and-licences).

Cette page n'est pas un conseil juridique. Photofacette est fournie sans aucune garantie.
