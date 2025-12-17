import streamlit as st
from fpdf import FPDF
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt
from io import BytesIO
import os

# ======================
# Sous-classe FPDF
# ======================
class PDF(FPDF):
    def header(self):
        self.add_font('DejaVu', '', 'fonts/DejaVuSans.ttf', uni=True)
        self.add_font('DejaVu', 'B', 'fonts/DejaVuSans-Bold.ttf', uni=True)
        self.set_fill_color(0, 51, 102)
        self.set_text_color(255, 255, 255)
        self.set_font("DejaVu", "B", 14)
        self.cell(0, 12, "📄 Rapport PFA : Segmentation & Features", ln=True, align="C", fill=True)
        self.ln(5)

    def chapter_title(self, title):
        self.set_font("DejaVu", "B", 12)
        self.set_text_color(0, 102, 204)
        self.set_fill_color(224, 235, 255)
        self.cell(0, 10, title, ln=True, fill=True)
        self.ln(4)

    def chapter_text(self, text):
        self.set_font("DejaVu", "", 11)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 8, text)
        self.ln(2)

# ======================
# Sauvegarde image
# ======================
def save_image(img, path):
    if isinstance(img, np.ndarray):
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        img = Image.fromarray(img)
    img.save(path)
    return path

# ======================
# Visualisation d'une couche de features
# ======================
def visualize_single_layer(layer_name, fmap, save_path="temp_layer.png", max_features=8, padding=5):
    if isinstance(fmap, torch.Tensor):
        fmap = fmap.detach().cpu().numpy()

    n_features = min(max_features, fmap.shape[0])
    combined = None
    for i in range(n_features):
        f = fmap[i]
        if f.ndim == 3:
            f = f[0]
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        if combined is None:
            combined = f
        else:
            pad = np.ones((f.shape[0], padding))
            combined = np.hstack((combined, pad, f))

    plt.figure(figsize=(10, 3))
    plt.imshow(combined, cmap="viridis")
    plt.axis("off")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path

# ======================
# Images en 2 colonnes
# ======================
def insert_images_table(pdf, paths, titles=None, widths=[80, 80], padding=10):
    col_widths = widths
    x_positions = [10, 110]
    y_start = pdf.get_y()
    row_height = 0

    for i, img_path in enumerate(paths):
        if img_path is None or not os.path.exists(img_path):
            continue

        col = i % 2
        row = i // 2
        x = x_positions[col]
        y = y_start + row * (row_height + padding)

        img = Image.open(img_path)
        w = col_widths[col]
        h = w * img.height / img.width

        pdf.set_xy(x, y)
        pdf.image(img_path, x=x, y=y, w=w)

        if titles and i < len(titles):
            pdf.set_xy(x, y + h + 2)
            pdf.set_font("DejaVu", "", 9)
            pdf.multi_cell(w, 5, titles[i], align="C")

        if h > row_height:
            row_height = h

    pdf.ln(row_height + padding)

# ======================
# Features avec titre + image + description
# ======================
def insert_feature_layer(pdf, layer_name, fmap, explanation):
    feat_path = visualize_single_layer(layer_name, fmap, save_path=f"temp_{layer_name}.png")

    pdf.set_font("DejaVu", "B", 11)
    pdf.set_text_color(0, 102, 204)
    pdf.multi_cell(0, 8, f"📌 {layer_name}")
    pdf.ln(2)

    page_width = pdf.w - 20
    pdf.image(feat_path, x=10, w=page_width-10)

    pdf.set_font("DejaVu", "", 10)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 6, explanation, align="C")
    pdf.ln(5)

    os.remove(feat_path)

# ======================
# Main Streamlit
# ======================
def show():
    st.title("📑 Génération du rapport PDF")

    if st.button("Générer et Télécharger le rapport PDF"):
        pdf = PDF()
        pdf.add_page()

        # --- Introduction ---
        pdf.chapter_title("Introduction")
        intro_text = (
            "Ce rapport présente les résultats du projet PFA : "
            "Segmentation sémantique des noyaux et extraction de caractéristiques discriminantes "
            "dans les images médicales. L’objectif est d’évaluer les modèles de segmentation et "
            "de visualiser les informations apprises par le réseau."
        )
        pdf.chapter_text(intro_text)

        # --- Image originale ---
        if "seg_image" in st.session_state:
            pdf.chapter_title("Image originale")
            orig_path = "temp_original.png"
            save_image(st.session_state["seg_image"], orig_path)
            pdf.image(orig_path, w=120, h=120)
            os.remove(orig_path)

        # --- Segmentation ---
        if "seg_image" in st.session_state and "seg_mask" in st.session_state:
            pdf.chapter_title("Segmentation")
            pdf.chapter_text(f"Modèle utilisé : {st.session_state.get('seg_model', 'N/A')}")
            seg_path = save_image(st.session_state["seg_image"], "temp_seg_image.png")
            mask_path = save_image(st.session_state["seg_mask"], "temp_seg_mask.png")
            insert_images_table(pdf, [seg_path, mask_path], titles=["Image originale", "Masque segmenté"])
            os.remove(seg_path)
            os.remove(mask_path)

        # --- analyse & features ---
        if "diag_image" in st.session_state and "diag_mask" in st.session_state:
            pdf.chapter_title("analyse")
            pdf.chapter_text(f"Modèle utilisé : {st.session_state.get('diag_model', 'N/A')}")
            diag_img_path = save_image(st.session_state["diag_image"], "temp_diag_image.png")
            diag_mask_path = save_image(st.session_state["diag_mask"], "temp_diag_mask.png")
            insert_images_table(pdf, [diag_img_path, diag_mask_path], titles=["Image analyse", "Masque analyse"])
            os.remove(diag_img_path)
            os.remove(diag_mask_path)

            if st.session_state.get("diag_features"):
                pdf.chapter_title("Caractéristiques discriminantes")
                pdf.chapter_text(
                    "Chaque couche du modèle apprend un niveau d’abstraction différent. "
                    "Voici une visualisation des cartes de caractéristiques extraites :"
                )

                layer_explanations = {
                    "c4.conv2": "🟢 Détection des bords et textures fines",
                    "c5.conv2": "🔵 Formes intermédiaires (organes, tissus)",
                    "c9.conv2": "🟣 Caractéristiques globales (zones entières)",
                    "conv3_1.conv2": "🟢 Structures locales (petits détails)",
                    "conv4_0.conv2": "🔵 Structures complexes (formes d’objets)",
                    "conv0_3.conv2": "🟣 Affinage final (segmentation précise)",
                    "enc1.2": "🟢 Contours et textures simples",
                    "enc2.2": "🔵 Formes et motifs intermédiaires",
                    "dec2_conv.2": "🟣 Caractéristiques haut niveau (zones sémantiques)",
                    "backbone.layer2.3.relu": "🟢 Détails intermédiaires",
                    "backbone.layer3.5.relu": "🔵 Contexte moyen (formes)",
                    "backbone.layer4.2.relu": "🟣 Contexte global (structures complètes)"
                }

                for layer_name, fmap in st.session_state["diag_features"].items():
                    explanation = layer_explanations.get(layer_name, "Caractéristique extraite")
                    insert_feature_layer(pdf, layer_name, fmap, explanation)

        # --- Téléchargement ---
        pdf_buffer = BytesIO()
        pdf.output(pdf_buffer)
        pdf_buffer.seek(0)

        st.download_button(
            label="⬇️ Télécharger le rapport PDF",
            data=pdf_buffer,
            file_name="rapport_PFA.pdf",
            mime="application/pdf"
        )
