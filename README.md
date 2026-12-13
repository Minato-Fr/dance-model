# Dance model

Des corps humains articulés pour la danse, préparés dans Blender pour Unreal Engine, avec un premier mouvement test : le **sugar push** (West Coast Swing), à deux danseurs.

## Contenu

### Danseurs réalistes (recommandé)

| Fichier | Rôle |
| --- | --- |
| `humans_rig.blend` | Leader (1,80 m) et follower (1,66 m), avec leurs contrôles pour créer des poses |
| `humans_sugar_push.blend` | La scène de danse, deux boucles de 6 temps |
| `humans_sugar_push.mp4` | Aperçu vidéo |
| `unreal/humans/SK_Leader.fbx`, `unreal/humans/SK_Follower.fbx` | Les deux corps et leurs squelettes pour Unreal |
| `unreal/humans/A_SugarPush_Leader.fbx`, `unreal/humans/A_SugarPush_Follower.fbx` | Leurs animations (une boucle de 6 temps, 30 images/s) |

### Première maquette

| Fichier | Rôle |
| --- | --- |
| `dancer_rig.blend` | Le danseur seul (1,75 m), avec ses contrôles |
| `sugar_push.blend`, `sugar_push_preview.mp4` | La scène de danse et son aperçu |
| `unreal/SK_Dancer.fbx` | Le corps et son squelette pour Unreal |
| `unreal/A_SugarPush_Leader.fbx`, `unreal/A_SugarPush_Follower.fbx` | Ses animations |

`scripts/` contient les scripts Python qui construisent le tout.

> **Correction :** la première version publiée de `unreal/SK_Dancer.fbx` était tournée d'un quart de tour par rapport à son squelette et se déformait en mouvement. Si tu l'as déjà importée, réimporte-la.

## Le squelette

- 61 os actifs, nommés comme ceux du mannequin d'Unreal, plus `root`
- Colonne en 5 segments et cou en 2 : le dos peut s'arrondir, s'ouvrir, s'incliner et tourner
- Limites de mouvement réalistes sur la colonne, la tête, les clavicules, les coudes, les poignets, les genoux, les chevilles et les doigts (pas encore sur les hanches ni le haut des bras)

### Contrôles principaux dans Blender

- `CTRL_back`, `CTRL_head` : une seule rotation répartie sur toute la colonne ou le cou
- `CTRL_foot_*`, `CTRL_heel_*`, `CTRL_knee_*` : pied, talon et direction du genou
- `CTRL_hand_*`, `CTRL_elbow_*` : main et direction du coude (propriétés `arm_ik_l` et `arm_ik_r` de l'objet à 1)

## Dans Unreal

Importer chaque corps, puis son animation sur le même squelette. Placer les deux danseurs au même point, le leader avec un lacet (yaw) de -90 et la follower de 90 : leurs mains se rejoignent.

Les danseurs réalistes ont été testés dans Unreal Engine 5.9.

## Tout reconstruire

Avec Blender 5.3. Les danseurs réalistes demandent l'extension gratuite [MPFB](https://extensions.blender.org/add-ons/mpfb/) (testé avec la 2.0.18) :

```powershell
blender -b --python scripts/human.py -- humans_rig.blend
blender -b humans_rig.blend --python scripts/sugar_push.py -- humans_sugar_push.blend
blender -b humans_sugar_push.blend --python scripts/export_unreal.py -- unreal/humans
blender -b humans_sugar_push.blend --python scripts/preview.py -- humans_sugar_push.mp4
```

Première maquette (la prise de mains a été réglée depuis pour les danseurs réalistes, elle sera donc un peu différente de `sugar_push.blend`) :

```powershell
blender -b --factory-startup --python scripts/body.py -- body.blend 2 110000
blender -b body.blend --python scripts/rig.py -- dancer_rig.blend
blender -b dancer_rig.blend --python scripts/sugar_push.py -- sugar_push.blend
blender -b sugar_push.blend --python scripts/export_unreal.py -- unreal
```

## Le mouvement

Le sugar push est animé à la main d'après la leçon [Sugar Push – The Heart of West Coast Swing](https://www.youtube.com/watch?v=mM86VQ_hViw). Ce n'est pas de la capture de mouvement.

## Crédits

Les corps réalistes sont créés avec [MPFB / MakeHuman](https://static.makehumancommunity.org/mpfb/downloads.html), dont les ressources de base sont [publiées en CC0](https://static.makehumancommunity.org/mpfb/faq/is_it_really_free.html).
