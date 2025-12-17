import streamlit as st
import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2

from historique import log_history
from sections.segmentation import load_model
import albumentations as A
from albumentations.pytorch import ToTensorV2

import sections.telechargement as telechargement

# ======================
# Explications des couches
# ======================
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

# ======================
# Couches à hooker
# ======================
feature_hooks = {
    "U-Net": ["c4.conv2", "c5.conv2", "c9.conv2"],
    "U-Net++": ["conv3_1.conv2", "conv4_0.conv2", "conv0_3.conv2"],
    "SegNet": ["enc1.2", "enc2.2", "dec2_conv.2"],
    "DeepLabv3": ["backbone.layer2.3.relu", 
                  "backbone.layer3.5.relu", 
                  "backbone.layer4.2.relu"]
}

# ======================
# Extraction des features
# ======================
def register_hooks(model, layers_to_hook):
    features_dict = {}

    def get_hook(name):
        def hook(module, input, output):
            features_dict[name] = output.detach()
        return hook

    for name, module in model.named_modules():
        if name in layers_to_hook:
            module.register_forward_hook(get_hook(name))

    return features_dict

# ======================
# Affichage des features
# ======================
def visualize_features(features_dict):
    for layer, fmap in features_dict.items():
        fmap = fmap[0].cpu().numpy()  # (C,H,W)
        explanation = layer_explanations.get(layer, "Caractéristique extraite")

        st.subheader(f"📌 {layer} – {explanation}")

        # afficher 4 cartes représentatives
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        for i in range(4):
            axes[i].imshow(fmap[i], cmap="viridis")
            axes[i].axis("off")
        st.pyplot(fig)

# ======================
# Main Streamlit UI
# ======================
def show():
    
    
    
    st.markdown("""
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

    <div class="section" style="margin-bottom:30px;">
        <h1 style="display:flex; align-items:center; gap:10px; ">
            <i class="fas fa-layer-group" style="color: orangered;"></i> 
            Visualisation des caractéristiques discriminantes
        </h1>
        <div class="section-text" style="background-color:#fff3e0; padding:20px; border-radius:10px; margin-top:15px; font-size:16px; line-height:1.6;">
            Cette section permet de <b>visualiser les caractéristiques discriminantes (features) extraites par le modèle</b> 
            à partir des images médicales.<br><br>
            Vous pouvez :
            <ul style="margin-left:20px;">
                <li><b>Uploader une image médicale</b> (formats supportés : PNG, JPG, JPEG, TIF, TIFF).</li>
                <li><b>Choisir un modèle de segmentation</b> (U-Net, Nested U-Net, SegNet, DeepLabv3).</li>
                <li>Observer les <b>cartes de features extraites</b>, représentant les informations apprises par le réseau pour différencier les structures cellulaires et tissus.</li>
            </ul>
            ⚡ Cela aide à comprendre comment le modèle interprète l’image et met en évidence les régions les plus importantes.
        </div>
    </div>
    """, unsafe_allow_html=True)

 # Texte explicatif
   
    uploaded_file = st.file_uploader("📤 Uploader une image médicale", type=["png", "jpg", "tif"])
    model_choice = st.selectbox("🧠 Choisir un modèle :", ["U-Net", "U-Net++", "SegNet", "DeepLabv3"])
    log_history(f"🧠 Modèle choisi pour features: {model_choice}")

    if uploaded_file:
        log_history(f"📤 Image uploadée: {uploaded_file.name}")
        img = Image.open(uploaded_file).convert("RGB")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Charger le modèle
        model = load_model(model_choice, device)
        model.eval()

        # Enregistrer les hooks
        features_dict = register_hooks(model, feature_hooks[model_choice])

        # Pré-traitement
        val_transform = A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        img_np = np.array(img)
        transformed = val_transform(image=img_np)
        input_tensor = transformed["image"].unsqueeze(0).to(device)

        # Forward
        with torch.no_grad():
            outputs = model(input_tensor)
        # Si outputs est un OrderedDict (ex: DeepLabv3)
        if isinstance(outputs, dict):
            # Par convention, le tenseur de sortie est sous la clé 'out'
            outputs = outputs['out']

        # ---- Post-traitement avec threshold et min_size ----
        mask_pred = None
        if outputs.shape[1] == 1:
            mask_pred = (torch.sigmoid(outputs) > st.session_state.threshold).squeeze().cpu().numpy().astype(np.uint8)
        else:
            mask_pred = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze().cpu().numpy()

        # Masque N&B
        mask_bw = np.zeros_like(mask_pred, dtype=np.uint8)
        mask_bw[mask_pred == 1] = 255

        # Filtrer les petites régions
        if st.session_state.min_size > 0:
            contours, _ = cv2.findContours(mask_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask_filtered = np.zeros_like(mask_bw)
            for cnt in contours:
                if cv2.contourArea(cnt) >= st.session_state.min_size:
                    cv2.drawContours(mask_filtered, [cnt], -1, 255, -1)
            mask_bw = mask_filtered

        log_history("⚡ Forward pass terminé avec seuil et filtrage appliqués")

        # Visualiser les features
        visualize_features(features_dict)

        # Afficher le masque filtré pour analyse
        st.subheader("🔹 Masque filtré selon seuil et min_size")
        plt.imshow(mask_bw, cmap="gray")
        plt.axis("off")
        st.pyplot(plt.gcf())

       # Sauvegarde des résultats pour le rapport
        st.session_state["diag_image"] = img
        st.session_state["diag_mask"] = mask_bw
        st.session_state["diag_model"] = model_choice
        st.session_state["diag_features"] = features_dict  

        st.success("✅ Résultats sauvegardés pour le rapport")
