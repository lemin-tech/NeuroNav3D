# NeuroNav 3D

Segmentation automatique de tumeurs cérébrales (**BraTS 2020**) et reconstruction
3D volumétrique, avec comparaison **U-Net 2D vs 3D U-Net (MONAI)**.

**Binôme** : Hajar EL YOUSFI, Mohamed Lemin KHATRY
**Échéance** : 31/12/2026 — **soutenance** : 4–8 janvier 2027

> Prototype pédagogique. **Aucune valeur diagnostique.**

---

<img width="1202" height="397" alt="image" src="https://github.com/user-attachments/assets/a5b201b4-cf8a-4005-a9c8-50df60dfbca6" />



## Voir les résultats et la démonstration

- **Résultats enregistrés** (sans exécution) : télécharger puis ouvrir `results/NeuroNav3D_resultats.html`. Métriques par patient : `results/*.csv`.
- **Interface graphique** : ouvrir `NeuroNav3D_demo.ipynb` dans Colab (GPU T4), puis *Tout exécuter* et ouvrir le lien `gradio.live`.
  Il faut le dossier `NeuroNav3D` à la racine de Mon Drive (non inclus dans ce dépôt) :
  `02_PREPROCESSING/` (3 zip), `03_MODELS/` (`2d_best.pth`, `3d_best.pth`), `04_RESULTS/` (`3d_test_metrics.csv`).
  Le lien est temporaire : relancer le notebook à chaque session.
- Les notebooks d'entraînement ne sont pas nécessaires pour la démonstration.

---

## Résultats (test, 23 patients)

| Région | Dice 2D | Dice 3D | HD95 2D (mm) | HD95 3D (mm) | Vol. 2D (%) | Vol. 3D (%) |
|---|---|---|---|---|---|---|
| WT | 0,853 ± 0,106 | 0,856 ± 0,115 | 14,2 | 11,1 | +10,5 | +12,7 |
| TC | 0,797 ± 0,227 | **0,834 ± 0,143** | 6,7 | 5,2 | +0,6 | +18,6 |
| ET | **0,725 ± 0,262** | 0,685 ± 0,297 | 6,1 | 4,9 | −2,5 | +16,6 |
| ED | 0,723 ± 0,154 | 0,726 ± 0,174 | 14,7 | 11,8 | +24,1 | +23,6 |

- Sur le sous-ensemble **ET+** : 2D **0,747** vs 3D **0,750** (l'écart ET brut vient
  des 2 patients ET−, où vide/vide vaut Dice = 1).
- **Wilcoxon apparié + bootstrap + Holm** : aucune différence significative
  (tous les IC 95 % contiennent 0). Tendance 3D sur les médianes et HD95.
- **Post-traitement (LCC/remplissage/cohérence)** : ablation **négative** en 3D
  (Dice global brut **0,7755** > LCC **0,7620**) ; pipeline brut conservé.
  En 2D, l'ablation est au contraire **positive** (brut **0,7744** → LCC **0,7867**).
- Les CSV de test (`results/`) contiennent `vol_abs_err_pct` à côté de l'erreur signée.
- **Analyse d'erreurs** : sur-segmentation dominante (18 vs 8 sous-segmentations),
  2 hallucinations ET sur patients ET−, effondrement sur les **petites lésions**
  (ET 0,86 → 0,49 ; ED 0,78 → 0,37).

## Pipeline

1. **Données** : BraTS 2020 (Kaggle), 368 patients complets ; 150 sélectionnés
   (50/tertile de volume WT, proportion ET conservée) ; split **105 / 22 / 23**
   (seed 42, stratifié sur la présence d'ET).
2. **Prétraitement** : recadrage bounding-box (marge 5), resize **160³**,
   z-score sur voxels non nuls, `float16` image / `uint8` label.
   Volumes via `voxels × scale_mm3 / 1000`.
3. **2D** : U-Net 4 niveaux, base 32, coupes axiales, 40 epochs, AdamW, DiceCE.
4. **3D** : MONAI 3D U-Net, patches 96³, 600 patches/epoch, 60 epochs,
   lr 5e-5, **perte FP32** (évite l'overflow FP16 à 96³), grad-clip 1.0.
   Inférence `SlidingWindowInferer` (96³, overlap 0,5, gaussien).
5. **Évaluation** : Dice, HD95 (surfaces 3×3×3 + distance transform), volumes cm³.
6. **Reconstruction** : marching cubes par région + spacing réel, export STL,
   rendu Plotly interactif.

## Structure

```
.
├── src/                                # code source (données, métriques, modèles, inférence, 3D)
├── tests/                              # tests pytest
├── scripts/                            # scripts d'analyse
├── notebooks/
│   └── COLAB_PREP_150.ipynb            # préparation des données
├── results/                            # métriques, figures, maillages, page HTML
├── COLAB_TRAIN_2D_final.ipynb
├── COLAB_TRAIN_3D_VERSION_FINAL.ipynb
├── NeuroNav3D_demo.ipynb               # interface graphique
├── requirements.txt
└── pytest.ini
```

## Installation

Python **3.10/3.11** recommandé (compatibilité PyTorch/MONAI).

```bash
pip install -r requirements.txt
pytest -q
```

## Données

BraTS 2020 n'est **pas** redistribué ici (licence). Téléchargement via Kaggle
`awsaf49/brats20-dataset-training-validation`, puis exécuter le notebook de
préparation (`notebooks/COLAB_PREP_150.ipynb`) pour produire :

```
02_PREPROCESSING/
├── BraTS20_Training_XXX.npz   # 150 patients
├── splits_150.json
└── preprocessed_150_part*.zip
```

## Entraînement (Google Colab, GPU T4)

| Notebook | Rôle |
|---|---|
| `notebooks/COLAB_PREP_150.ipynb` | préparation 150 patients + split |
| `COLAB_TRAIN_2D_final.ipynb` | U-Net 2D + test |
| `COLAB_TRAIN_3D_VERSION_FINAL.ipynb` | 3D U-Net stabilisé + test + comparaison |

Le run 3D final utilise une **perte en FP32** : `criterion(logits.float(), y)`
hors autocast, `GradScaler(init_scale=1024)`, gradient clipping 1.0.

## Évaluation

```bash
python -m src.evaluate \
  --data-dir preprocessed \
  --splits splits_150.json \
  --checkpoint checkpoints/3d_best.pth \
  --model 3d \
  --out results/3d_test_metrics.csv
```

## Reconstruction 3D

```python
from src.data import load_patient, regions
from src.reconstruct import build_mesh, export_stl, plotly_figure

p = load_patient("preprocessed/BraTS20_Training_348.npz")
masks = regions(p["label"])
mesh = build_mesh(masks["WT"], p["spacing"])
export_stl(mesh, "results/meshes/348_WT.stl")
plotly_figure(masks, p["spacing"], title="348 — GT").write_html("results/recon_348.html")
```

Le **volume** est toujours calculé sur le masque voxel
(`voxels × scale_mm3 / 1000`), jamais sur le mesh lissé.

Visionneuse native **PyVista/VTK** (fenêtre interactive : rotation, zoom, légende) :

```bash
python -m src.viewer --meshes-dir results/meshes \
  --patient BraTS20_Training_348 --tag pred
```

Les exports `.vtp` / `.vtm` s'ouvrent aussi dans **3D Slicer** ou **ParaView**.

## Reproductibilité

- Seed **42** partout, split figé dans `splits_150.json`.
- Test utilisé **une seule fois**, à la fin.
- Métriques, ablations et figures disponibles dans `results/`.

## Limites

- Test réduit (**n = 23**), split unique, **pas de cross-validation**.
- Budgets d'entraînement différents (2D 40 epochs vs 3D 60).
- Petites lésions et patients ET− = principales sources d'erreur.
- Repère de visualisation = axes voxel (pas RAS).
- **Usage pédagogique uniquement**, hors dispositif médical.

## Références

- Ronneberger et al., *U-Net*, 2015.
- Çiçek et al., *3D U-Net*, 2016.
- Isensee et al., *nnU-Net*, 2021.
- Menze et al., *BraTS*, 2015.
- Cardoso et al., *MONAI*, 2022.
- Lorensen & Cline, *Marching Cubes*, 1987.
