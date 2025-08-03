# CBIR - Recherche d'Images Basée sur le Contenu

Cette application Web permet de retrouver des images similaires à partir d’une image requête en utilisant descripteurs visuels (GLCM, Haralick, BiT).

## 📁 Structure du projet

- `data/train_images/` : Dossier des images utilisées pour l'indexation
- `descriptors/` : Contient les fichiers `.npy` générés
- `app/` : Contient l'application Streamlit (`cbir_app.py`)
- `utils/` : Contient les fonctions de traitement (`features.py`, `distance.py`)

## ▶️ Exécution

### 1. Installer les dépendances :
```bash
pip install streamlit opencv-python scikit-image mahotas numpy scipy
