# 🧠 PFA – Segmentation sémantique et extraction automatique de caractéristiques discriminantes dans les images médicales

## 📌 Description
Ce projet de fin d’études (PFA) porte sur la **segmentation sémantique d’images médicales** à l’aide de **réseaux de neurones profonds**.  
L’objectif principal est de segmenter automatiquement les noyaux cellulaires à partir du dataset **MoNuSeg**, puis d’extraire des **caractéristiques discriminantes** à partir des couches internes des modèles.

---

## 🎯 Objectifs
- Implémenter des modèles de segmentation sémantique (U-Net, Nested U-Net, SegNet, DeepLabv3)
- Entraîner et évaluer les modèles sur le dataset **MoNuSeg**
- Évaluer les performances avec le **Dice Score**
- Extraire des caractéristiques discriminantes à partir des feature maps
- Déployer une **application web avec Streamlit** pour tester la segmentation

---

---

## 🧪 Dataset
- **MoNuSeg 2018**
- Images histopathologiques avec masques de noyaux cellulaires
- Données utilisées :  
  - `MoNuSeg2018TrainingData`
  - `MoNuSegTestData`

---

## 🛠️ Technologies utilisées
- Python 3.9+
- PyTorch
- NumPy, OpenCV, Matplotlib
- Albumentations (augmentation de données)
- Streamlit (application web)
- Google Colab (entraînement)

---

## 📊 Métriques d’évaluation
- Dice Coefficient
- Visualisation des masques prédits vs ground truth

---

## 🚀 Lancement de l’application Streamlit
```bash
streamlit run streamlit_app/app.py


éalisé par

Hasna Bouali
Master Data Science
Projet de Fin d’Études – 2025

