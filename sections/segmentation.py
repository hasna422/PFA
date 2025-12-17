#segmentation
import streamlit as st
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Importer tes modèles
from models.unet import UNet
from models.unetpp import NestedUNet
from models.segnet import SegNet
from models.deeplabv3 import get_deeplabv3
import sections.telechargement as telechargement
from train_deeplab import init_weights, replace_bn_with_gn
from historique import log_history

# ======================
# Charger modèle
# ======================
def load_model(model_name, device):
    if model_name == "U-Net":
        model = UNet(n_channels=3, n_classes=1)
        model.load_state_dict(torch.load("trained_models/best_UNet.pth", map_location=device))
        st.success("U-Net model loaded successfully!")
    elif model_name == "U-Net++":
        model = NestedUNet(num_classes=1, input_channels=3)
        model.load_state_dict(torch.load("trained_models/best_UNet++.pth", map_location=device))
        st.success("U-Net++ model loaded successfully!")
    elif model_name == "SegNet":
        model = SegNet(in_channels=3, num_classes=1)
        model.load_state_dict(torch.load("trained_models/best_SegNet.pth", map_location=device))
        st.success("SegNet model loaded successfully!")
    elif model_name == "DeepLabv3":
        model = get_deeplabv3(num_classes=1, backbone="resnet50", pretrained=False)
        model = replace_bn_with_gn(model)   # 🔑 garder la même archi qu’à l’entraînement
        model.apply(init_weights)           # (facultatif si tu charges un state_dict)
        
        state_dict = torch.load("trained_models/best_DeepLabv3.pth", map_location=device)
        try:
            model.load_state_dict(state_dict)
            st.success("DeepLabV3 model loaded successfully!")
        except Exception as e:
            st.error(f"Error loading DeepLabV3 model: {str(e)}")
            return None
    else:
        raise ValueError("Modèle non reconnu")
    
    model.to(device)
    model.eval()
    return model

# ======================
# Prédire et générer masque N&B
# ======================
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2  # pour filtrer les petites régions


# Pré-traitement pour l'inférence (comme get_val_augmentations)
val_transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

def show_prediction_sample(model, image, device, model_name):
    """
    Affiche l'image originale et le masque prédit (N&B) côté à côte dans Streamlit
    avec seuil et filtrage de petites régions.
    """
    model.eval()

    # Conversion PIL -> numpy
    img_np = np.array(image)

    # Prétraitement
    transformed = val_transform(image=img_np)
    input_tensor = transformed["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)

        if model_name == "DeepLabv3":
            if isinstance(outputs, dict) and "out" in outputs:
                outputs = outputs["out"]
            elif hasattr(outputs, "out"):
                outputs = outputs.out

        if isinstance(outputs, tuple):
            outputs = outputs[0]

        # Appliquer le seuil défini par l'utilisateur
        if outputs.shape[1] == 1:
            mask_pred = (torch.sigmoid(outputs) > st.session_state.threshold).squeeze().cpu().numpy().astype(np.uint8)
        else:
            probs = F.softmax(outputs, dim=1)
            mask_pred = torch.argmax(probs, dim=1).squeeze().cpu().numpy()

    # Masque N&B
    mask_bw = np.zeros_like(mask_pred, dtype=np.uint8)
    mask_bw[mask_pred == 1] = 255

    # Filtrer les petits objets si min_size > 0
    if st.session_state.min_size > 0:
        # Trouver contours
        contours, _ = cv2.findContours(mask_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask_filtered = np.zeros_like(mask_bw)
        for cnt in contours:
            if cv2.contourArea(cnt) >= st.session_state.min_size:
                cv2.drawContours(mask_filtered, [cnt], -1, 255, -1)
        mask_bw = mask_filtered

    # Redimensionner l'image originale pour affichage
    img_resized = image.resize((256, 256))

    # Affichage
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].imshow(img_resized)
    axs[0].set_title("Image originale")
    axs[1].imshow(mask_bw, cmap="gray")
    axs[1].set_title("Masque prédit")
    for ax in axs:
        ax.axis("off")
    plt.tight_layout()

    st.pyplot(fig)

# ======================
# Streamlit UI
# ======================
def show():
    uploaded_file = st.file_uploader("📤 Uploader une image médicale", type=["png","jpg","tif"])
    model_choice = st.selectbox("🧠 Choisir un modèle :", ["U-Net", "U-Net++", "SegNet", "DeepLabv3"])

    if uploaded_file:
        img = Image.open(uploaded_file).convert("RGB")
        log_history("📤 Image uploadée par l'utilisateur")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(model_choice, device)
        log_history(f"🧠 Modèle sélectionné : {model_choice}")

        if model is not None:
            # Afficher l'image et le masque côté à côte
            mask_bw = show_prediction_sample(model, img, device, model_choice)

           
        # Sauvegarder dans la session
        st.session_state["seg_image"] = img
        st.session_state["seg_mask"] = mask_bw
        st.session_state["seg_model"] = model_choice

        st.success("✅ Segmentation sauvegardée pour le rapport")