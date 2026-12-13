# Dance model

Un corps humain articulé pour la danse, construit dans Blender et préparé pour Unreal Engine, avec un premier mouvement test : le **sugar push** (West Coast Swing), à deux danseurs.

## Contenu

| Fichier | Rôle |
| --- | --- |
| `dancer_rig.blend` | Le danseur seul, avec ses contrôles pour créer des poses |
| `sugar_push.blend` | La scène avec leader et follower, deux boucles de 6 temps |
| `sugar_push_preview.mp4` | Aperçu vidéo |
| `unreal/SK_Dancer.fbx` | Le corps et son squelette pour Unreal |
| `unreal/A_SugarPush_Leader.fbx`, `unreal/A_SugarPush_Follower.fbx` | Les animations (une boucle de 6 temps, 30 images/s) |
| `scripts/` | Les scripts Python qui construisent le tout |

## Le personnage

- 1,75 m, une seule peau continue, environ 75 000 points
- 61 os actifs, nommés comme ceux du mannequin d'Unreal
- Colonne en 5 segments et cou en 2 : le dos peut s'arrondir, s'ouvrir, s'incliner et tourner
- Limites de mouvement réalistes sur la colonne, la tête, les clavicules, les coudes, les poignets, les genoux, les chevilles et les doigts (pas encore sur les hanches ni le haut des bras)

### Contrôles principaux dans Blender

- `CTRL_back`, `CTRL_head` : une seule rotation répartie sur toute la colonne ou le cou
- `CTRL_foot_*`, `CTRL_heel_*`, `CTRL_knee_*` : pied, talon et direction du genou
- `CTRL_hand_*`, `CTRL_elbow_*` : main et direction du coude (propriétés `arm_ik_l` et `arm_ik_r` de l'objet à 1)

## Tout reconstruire

Avec Blender 5.3 :

```powershell
blender -b --factory-startup --python scripts/body.py -- body.blend 2 110000
blender -b body.blend --python scripts/rig.py -- dancer_rig.blend
blender -b dancer_rig.blend --python scripts/sugar_push.py -- sugar_push.blend
blender -b sugar_push.blend --python scripts/export_unreal.py -- unreal
blender -b sugar_push.blend --python scripts/preview.py -- sugar_push_preview.mp4
```

## Le mouvement

Le sugar push est animé à la main d'après la leçon [Sugar Push – The Heart of West Coast Swing](https://www.youtube.com/watch?v=mM86VQ_hViw). Ce n'est pas de la capture de mouvement.
