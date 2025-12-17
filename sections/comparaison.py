# comparaison.py
from io import BytesIO
import os
from fpdf import FPDF
from io import BytesIO
import base64
from PIL import Image
import streamlit as st 
from historique import log_history
 # Export des résultats
from fpdf import FPDF
from io import BytesIO
import os
from PIL import Image
def show():
    st.markdown("""
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

        <div class="section" style="margin-bottom: 30px;">
            <div class="section-title" style="display:flex; align-items:center; gap:10px; font-size:24px; color:black;">
                <i class="fas fa-balance-scale"></i> 
                Comparaison des Modèles
            </div>
            <div style="background-color: #e8f5e9; padding: 20px; border-radius: 10px; margin-top:15px;">
                <h4 style="color: #2E7D32; margin-top: 0; display:flex; align-items:center; gap:10px;">
                    <i class="fas fa-chart-bar"></i> Analyse Comparative des Performances
                </h4>
                <p style="font-size:16px; line-height:1.6;">
                    Cette section vous permet de comparer les différentes architectures de modèles de segmentation entraînées pour votre PFA.
                    Vous pouvez visualiser les courbes d'apprentissage et les exemples de prédictions sur des images de test,
                    afin de mieux comprendre les forces et faiblesses de chaque modèle.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)


    # Description des modèles
    model_descriptions = {
        "UNet": "UNet est une architecture conçue pour la segmentation d’images biomédicales. "
                "Elle combine un encoder pour capturer le contexte et un decoder pour localiser précisément les objets. "
                "Idéal pour segmenter les noyaux dans les images histologiques.",
        "UNet++": "UNet++ améliore UNet avec des connexions denses entre encoder et decoder. "
                  "Elle réduit l’écart sémantique et améliore la précision sur les petits objets comme les noyaux.",
        "SegNet": "SegNet utilise un mécanisme d’upsampling basé sur les indices de max-pooling. "
                  "Il est efficace en mémoire et adapté aux images grandes tailles, mais peut être moins précis sur les détails fins.",
        "DeepLabV3": "DeepLabV3 utilise des convolutions dilatées et ASPP pour capturer le contexte multi-échelle. "
                     "Il est performant pour segmenter des structures de tailles variées mais nécessite plus de ressources."
    }

    models = ["UNet", "UNet++", "SegNet", "DeepLabV3"]
    tabs = st.tabs(models)

    for i, model in enumerate(models):
        with tabs[i]:
            # Description du modèle spécifique
            st.markdown(f"### {model}\n{model_descriptions[model]}", unsafe_allow_html=True)

            if st.session_state.show_details:
                st.subheader(f"Analyse détaillée: {model}")
                log_history(f"🔹 Consultation des résultats pour le modèle {model}")

                model_path = f"graphes/{model}"
                 
                # Courbe d'apprentissage
                learning_curve_path = f"{model_path}/learning_curve.png"
                if os.path.exists(learning_curve_path):
                    st.image(learning_curve_path, caption="Courbe d'apprentissage")
                    log_history(f"📈 Courbe d'apprentissage affichée pour {model}")
                else:
                    st.info("Courbe d'apprentissage non disponible")

                # Exemples de prédictions
                st.subheader("Exemples de prédictions")
                pred_col1, pred_col2, pred_col3 = st.columns(3)
                pred_path_val = f"{model_path}/predictions_val"
                pred_path_test = f"{model_path}/predictions_test"
                pred_path = pred_path_val if os.path.exists(pred_path_val) else pred_path_test

                if os.path.exists(pred_path):
                    sample_files = [f for f in os.listdir(pred_path) if f.startswith("sample_") and f.endswith(".png")]
                    sample_files.sort()
                    for j, col in enumerate([pred_col1, pred_col2, pred_col3]):
                        if j < len(sample_files):
                            sample_path = os.path.join(pred_path, sample_files[j])
                            with col:
                                st.image(sample_path, caption=f"Exemple {j+1}", use_container_width=True)
                                log_history(f"🖼 Exemple {j+1} affiché pour {model}")
                        else:
                            with col:
                                st.info(f"Exemple {j+1} non disponible")
                else:
                    st.info("Aucune prédiction disponible pour ce modèle")

               

                if st.session_state.export_results and os.path.exists(model_path):
                    # -------------------------
                # Génération du PDF si option activée
                # -------------------------
                    model_name = os.path.basename(model_path)
                    description = model_descriptions.get(model_name, "")
                    pdf = FPDF()
                    pdf.set_auto_page_break(auto=True, margin=15)

                    # Ajouter la police DejaVu (Unicode)
                    # Téléchargez DejaVuSans.ttf et placez-le dans le dossier 'fonts/' de votre projet
                    pdf.add_font('DejaVu', '', 'fonts/DejaVuSans.ttf', uni=True)
                    pdf.add_font('DejaVu', 'B', 'fonts/DejaVuSans-Bold.ttf', uni=True)

                    # Page de titre avec description
                    pdf.add_page()
                    pdf.set_font("DejaVu", 'B', 16)
                    pdf.multi_cell(0, 10, f"Modèle : {model_name}", align="C")
                    pdf.ln(5)
                    pdf.set_font("DejaVu", '', 12)
                    pdf.multi_cell(0, 8, description, align="L")
                    pdf.ln(10)

                    # Parcourir les images du modèle
                    for foldername, _, filenames in os.walk(model_path):
                        for filename in filenames:
                            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                                file_path = os.path.join(foldername, filename)
                                pdf.add_page()

                                # Titre pour chaque image
                                pdf.set_font("DejaVu", 'B', 12)
                                pdf.cell(0, 10, f"Image : {filename}", ln=True, align="C")
                                pdf.ln(5)

                                # Ajuster l'image à la page
                                img = Image.open(file_path)
                                width, height = img.size
                                pdf_w, pdf_h = 180, 250
                                aspect = width / height

                                if width > height:
                                    w = pdf_w
                                    h = pdf_w / aspect
                                else:
                                    h = pdf_h
                                    w = pdf_h * aspect

                                pdf.image(file_path, x=15, y=None, w=w, h=h)

                    # Sauvegarder dans un buffer pour Streamlit
                    pdf_buffer = BytesIO()
                    pdf.output(pdf_buffer)
                    pdf_buffer.seek(0)

                    # Bouton pour télécharger
                    st.download_button(
                        label=f"Télécharger tous les résultats de {model_name} en PDF",
                        data=pdf_buffer,
                        file_name=f"export_{model_name}.pdf",
                        mime="application/pdf"
                    )

                    st.success("✅ PDF généré avec succès !")
                   
                   
                   
                   
# Ajouter du CSS pour améliorer l'apparence
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0px 0px;
        gap: 8px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: bold;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #2E7D32;
        color: white;
    }
    
    .section {
        background: white;
        border-radius: 20px;
        padding: 30px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.08);
        margin-bottom: 30px;
        border: 1px solid #eef2f7;
    }
    
    .section-title {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 25px;
        color: #2c3e50;
        display: flex;
        align-items: center;
        gap: 12px;
        border-bottom: 2px solid #eef2f7;
        padding-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

