import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

# =====================
# Page config
# =====================
st.set_page_config(
    page_title="PFA Dashboard",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded"
)

# =====================
# Session state
# =====================
if "selected_section" not in st.session_state:
    st.session_state.selected_section = "Accueil"
if "theme" not in st.session_state:
    st.session_state.theme = "light"
if "uploaded_img" not in st.session_state:
    st.session_state.uploaded_img = None

# =====================
# CSS global amélioré
# =====================
st.markdown("""
<style>
/* Body */
body, .stApp {
    background: linear-gradient(135deg, #f5f7fa 0%, #e4edf5 100%);
    color: #2c3e50;
    font-family: 'Poppins', sans-serif;
    background-attachment: fixed;
}

/* Header */
.header {
    background:  #2E7D32;
    padding: 25px;
    border-radius: 0 0 20px 20px;
    text-align: center;
    color: white;
    font-size: 32px;
    box-shadow: 0 4px 20px rgba(13, 71, 161, 0.3);
    position: relative;
    overflow: hidden;
    margin-bottom: 30px;
}
.header::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: url("data:image/svg+xml,%3Csvg width='100' height='100' viewBox='0 0 100 100' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M11 18c3.866 0 7-3.134 7-7s-3.134-7-7-7-7 3.134-7 7 3.134 7 7 7zm48 25c3.866 0 7-3.134 7-7s-3.134-7-7-7-7 3.134-7 7 3.134 7 7 7zm-43-7c1.657 0 3-1.343 3-3s-1.343-3-3-3-3 1.343-3 3 1.343 3 3 3zm63 31c1.657 0 3-1.343 3-3s-1.343-3-3-3-3 1.343-3 3 1.343 3 3 3zM34 90c1.657 0 3-1.343 3-3s-1.343-3-3-3-3 1.343-3 3 1.343 3 3 3zm56-76c1.657 0 3-1.343 3-3s-1.343-3-3-3-3 1.343-3 3 1.343 3 3 3zM12 86c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm28-65c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm23-11c2.76 0 5-2.24 5-5s-2.24-5-5-5-5 2.24-5 5 2.24 5 5 5zm-6 60c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm29 22c2.76 0 5-2.24 5-5s-2.24-5-5-5-5 2.24-5 5 2.24 5 5 5zM32 63c2.76 0 5-2.24 5-5s-2.24-5-5-5-5 2.24-5 5 2.24 5 5 5zm57-13c2.76 0 5-2.24 5-5s-2.24-5-5-5-5 2.24-5 5 2.24 5 5 5zm-9-21c1.105 0 2-.895 2-2s-.895-2-2-2-2 .895-2 2 .895 2 2 2zM60 91c1.105 0 2-.895 2-2s-.895-2-2-2-2 .895-2 2 .895 2 2 2zM35 41c1.105 0 2-.895 2-2s-.895-2-2-2-2 .895-2 2 .895 2 2 2zM12 60c1.105 0 2-.895 2-2s-.895-2-2-2-2 .895-2 2 .895 2 2 2z' fill='%23000000' fill-opacity='0.05' fill-rule='evenodd'/%3E%3C/svg%3E");
    opacity: 0.1;
}

/* Navbar horizontale */
.navbar {
    display: flex;
    justify-content: center;
    background:#2E7D32;
    padding: 0.5rem;
    border-radius: 12px;
    margin: 20px auto 30px;
    gap: 10px;
    width: fit-content;
    box-shadow: 0 4px 15px rgba(13, 71, 161, 0.2);
}
.navbar a {
    color: white;
    text-decoration: none;
    padding: 0.8rem 1.5rem;
    font-weight: 600;
    border-radius: 8px;
    transition: all 0.3s ease;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 16px;
}
.navbar a:hover {
    background: rgba(255, 255, 255, 0.15);
    transform: translateY(-2px);
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
}
.navbar .active {
    background: rgba(255, 255, 255, 0.25);
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.1);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
    border-right: 1px solid #e0e0e0;
    box-shadow: 5px 0 15px rgba(0, 0, 0, 0.03);
}
.sidebar .sidebar-content {
    padding: 20px 15px;
    color: #2c3e50;
}

/* Tiles */
.tile-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 20px;
    margin: 25px 0;
}
.tile {
    border-radius: 16px;
    padding: 25px 15px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    background: white;
    position: relative;
    overflow: hidden;
    border: none;
}
.tile::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 5px;
    background: linear-gradient(90deg, #0d47a1 0%, #1976d2 100%);
}
.tile:hover {
    transform: translateY(-7px);
    box-shadow: 0 12px 25px rgba(0, 0, 0, 0.15);
}
.tile-icon {
    font-size: 48px;
    margin-bottom: 15px;
    background: linear-gradient(135deg, #0d47a1 0%, #1976d2 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.tile-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 8px;
    color: #2c3e50;
}
.tile-desc {
    font-size: 14px;
    color: #546e7a;
}

/* Metrics cards */
.metrics-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 20px;
    margin: 25px 0;
}
.metric-card {
    border-radius: 16px;
    padding: 25px;
    background: white;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
    text-align: center;
}
.metric-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 5px;
    background: linear-gradient(90deg, #0d47a1 0%, #1976d2 100%);
}
.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 25px rgba(0, 0, 0, 0.15);
}
.metric-title { 
    font-size: 16px; 
    color: #546e7a; 
    margin-bottom: 12px; 
    font-weight: 500;
}
.metric-value { 
    font-size: 36px; 
    font-weight: 700; 
    color: #2c3e50; 
    margin: 10px 0;
    background: linear-gradient(135deg, #0d47a1 0%, #1976d2 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.metric-delta {
    font-size: 14px;
    font-weight: 600;
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    background: #e3f2fd;
    color: #1976d2;
}

/* Boutons */
.stButton>button {
    border-radius: 12px !important;
    padding: 10px 24px !important;
    background: linear-gradient(135deg, #0d47a1 0%, #1976d2 100%) !important;
    color: white !important;
    border: none !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 12px rgba(25, 118, 210, 0.3) !important;
}
.stButton>button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 6px 16px rgba(25, 118, 210, 0.4) !important;
}

/* File Uploader */
.stFileUploader>div>div {
    border: 2px dashed #1976d2 !important;
    border-radius: 16px !important;
    background: rgba(25, 118, 210, 0.05) !important;
}

/* Footer */
.footer {
    background: white;
    padding: 15px;
    text-align: center;
    color: black;
    position: fixed;
    bottom: 0;
    width: 100%;
    font-size: 14px;
    box-shadow: 0 -4px 15px rgba(13, 71, 161, 0.2);
    z-index: 100;
}

/* Sections */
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

/* Charts */
.chart-container {
    background: white;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    margin: 20px 0;
}

/* Image Processing */
.image-container {
    display: flex;
    gap: 30px;
    margin: 25px 0;
}
.image-card {
    flex: 1;
    background: white;
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
}
.image-title {
    padding: 15px 20px;
    background: #f8f9fa;
    font-weight: 600;
    color: #2c3e50;
    border-bottom: 1px solid #eef2f7;
}
.image-content {
    padding: 20px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# =====================
# Header amélioré
# =====================
st.markdown("""
<div class="header">
    <div style="font-size:42px; margin-bottom:10px;">🧬 SEGMENTATION SÉMANTIQUE DES NOYAUX MÉDICAUX</div>
    <div style="font-size:20px; opacity:0.9;">Extraction automatique de caractéristiques discriminantes et analyse avancée</div>
</div>
""", unsafe_allow_html=True)

# =====================
# Sidebar paramètres
# =====================
with st.sidebar:
    st.title("⚙️ Paramètres")
    theme_option = st.selectbox("Choisir le thème", ["light", "dark"], index=0)
    st.session_state.theme = theme_option
    
    st.markdown("---")
    st.subheader("🔍 Options d'analyse")
    threshold = st.slider("Seuil de segmentation", 0.1, 1.0, 0.5)
    min_size = st.slider("Taille minimale des objets", 10, 500, 50)
    
    st.markdown("---")
    st.subheader("📊 Métriques")
    st.checkbox("Afficher les détails", value=True)
    st.checkbox("Exporter les résultats", value=False)
    
    st.markdown("---")
    st.markdown("**Développé par:** Hasna Bouali")
    st.markdown("**Contact:** contact@medicalanalysis.ai")

# =====================
# Navbar horizontale
# =====================
sections = {
    "Accueil": "🏠",
    "Segmentation": "🔍",
    "Features": "📊",
    "Comparaison modèles": "⚖️",
    "Diagnostic": "🩺",
    "Téléchargement": "💾"
}

# Lire le paramètre URL
if "page" in st.query_params:
    page = st.query_params["page"][0]
    if page in sections:
        st.session_state.selected_section = page

navbar_html = '<div class="navbar">'
for section, icon in sections.items():
    active_class = "active" if section == st.session_state.selected_section else ""
    navbar_html += f'<a href="?page={section}" class="{active_class}">{icon} {section}</a>'
navbar_html += '</div>'

st.markdown(navbar_html, unsafe_allow_html=True)

# =====================
# Contenu des pages amélioré
# =====================
s = st.session_state.selected_section

# ----- Accueil -----
if s == "Accueil":
    with st.container():
        st.markdown('<div class="section"><div class="section-title">🏠 Tableau de Bord</div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div style="text-align:center; margin:20px 0 30px; font-size:18px; line-height:1.6;">
            Bienvenue sur la plateforme d'analyse avancée pour la segmentation sémantique et l'extraction de caractéristiques discriminantes des noyaux dans les images médicales.
            Cette application permet de visualiser, analyser et diagnostiquer les structures nucléaires avec une précision inégalée.
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("🔬 Modèles de Segmentation")
        col1, col2, col3, col4 = st.columns(4)
        models = {
            "U-Net": "Architecture classique optimisée pour la segmentation médicale",
            "U-Net++": "Chemins denses pour une capture de caractéristiques améliorée",
            "SegNet": "Encodeur-décodeur léger pour une exécution rapide",
            "DeepLabv3+": "Contexte global avec convolution atrous"
        }
        
        for col, (name, desc) in zip([col1, col2, col3, col4], models.items()):
            with col:
                st.markdown(f"""
                <div class="tile">
                    <div class="tile-icon">🧠</div>
                    <div class="tile-title">{name}</div>
                    <div class="tile-desc">{desc}</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.subheader("📊 Performance Globale")
        cols = st.columns(4)
        metrics = [
            {"title": "Dice Score", "value": "0.92", "delta": "+0.05"},
            {"title": "IoU", "value": "0.87", "delta": "+0.04"},
            {"title": "Precision", "value": "0.94", "delta": "+0.03"},
            {"title": "Recall", "value": "0.89", "delta": "+0.02"}
        ]
        
        for col, metric in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">{metric['title']}</div>
                    <div class="metric-value">{metric['value']}</div>
                    <div class="metric-delta">{metric['delta']}</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Graphique de performance
        st.subheader("📈 Évolution des Performances")
        epochs = np.arange(1, 21)
        dice_scores = np.linspace(0.65, 0.92, 20) + np.random.normal(0, 0.02, 20)
        iou_scores = np.linspace(0.60, 0.87, 20) + np.random.normal(0, 0.02, 20)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=dice_scores, mode='lines+markers', 
                                name='Dice Score', line=dict(color='#1976d2', width=3)))
        fig.add_trace(go.Scatter(x=epochs, y=iou_scores, mode='lines+markers', 
                                name='IoU', line=dict(color='#0d47a1', width=3)))
        
        fig.update_layout(
            height=400,
            title='Progression des métriques pendant l\'entraînement',
            xaxis_title='Époques',
            yaxis_title='Score',
            template='plotly_white',
            hovermode='x unified',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

# ----- Segmentation -----
elif s == "Segmentation":
    with st.container():
        st.markdown('<div class="section"><div class="section-title">🔍 Segmentation des Noyaux</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            uploaded_file = st.file_uploader("📤 Uploader une image médicale", type=["png","jpg","tif"], 
                                            help="Formats acceptés: PNG, JPG, TIFF")
        
        if uploaded_file or st.session_state.uploaded_img:
            if uploaded_file:
                st.session_state.uploaded_img = Image.open(uploaded_file)
            
            img = st.session_state.uploaded_img
            st.success("✅ Image chargée avec succès !")
            
            # Simulation de segmentation
            st.subheader("Résultats de Segmentation")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="image-card"><div class="image-title">Image Originale</div>', unsafe_allow_html=True)
                st.image(img, use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Générer une image segmentée simulée
            np_img = np.array(img.convert('L'))
            threshold_value = np.percentile(np_img, 70)
            mask = np_img > threshold_value
            
            # Appliquer un effet visuel
            segmented = np.zeros((*np_img.shape, 3), dtype=np.uint8)
            segmented[mask] = [25, 118, 210]  # Couleur bleue
            
            with col2:
                st.markdown('<div class="image-card"><div class="image-title">Masque de Segmentation</div>', unsafe_allow_html=True)
                st.image(segmented, use_column_width=True, clamp=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Statistiques
            st.subheader("📈 Statistiques de Segmentation")
            cols = st.columns(4)
            stats = [
                {"title": "Noyaux détectés", "value": "42", "delta": ""},
                {"title": "Surface moyenne", "value": "128px²", "delta": ""},
                {"title": "Intensité moyenne", "value": "186", "delta": "-2.3%"},
                {"title": "Couverture", "value": "68%", "delta": "+4.1%"}
            ]
            
            for col, stat in zip(cols, stats):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">{stat['title']}</div>
                        <div class="metric-value">{stat['value']}</div>
                        <div class="metric-delta">{stat['delta']}</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        else:
            st.info("ℹ️ Veuillez uploader une image pour commencer l'analyse")
            
        st.markdown('</div>', unsafe_allow_html=True)

# ----- Features -----
elif s == "Features":
    with st.container():
        st.markdown('<div class="section"><div class="section-title">📊 Caractéristiques Extraites</div>', unsafe_allow_html=True)
        
        st.subheader("Distribution des Caractéristiques")
        
        # Créer des données simulées
        features = {
            "Taille": np.random.normal(150, 30, 200),
            "Intensité": np.random.gamma(2, 30, 200),
            "Circularité": np.random.beta(2, 5, 200) * 0.8 + 0.2,
            "Texture": np.random.lognormal(2, 0.3, 200)
        }
        
        selected_feature = st.selectbox("Sélectionner une caractéristique", list(features.keys()))
        
        # Histogramme avec Plotly
        fig = px.histogram(
            x=features[selected_feature],
            nbins=30,
            color_discrete_sequence=['#1976d2'],
            opacity=0.85,
            height=400
        )
        
        fig.update_layout(
            title=f'Distribution de la caractéristique: {selected_feature}',
            xaxis_title=selected_feature,
            yaxis_title='Fréquence',
            showlegend=False,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Nuage de points
        st.subheader("Corrélations entre Caractéristiques")
        col1, col2 = st.columns(2)
        
        with col1:
            x_feature = st.selectbox("Axe X", list(features.keys()), index=0)
        with col2:
            y_feature = st.selectbox("Axe Y", list(features.keys()), index=1)
        
        fig = px.scatter(
            x=features[x_feature],
            y=features[y_feature],
            color=features["Circularité"],
            color_continuous_scale='Blues',
            height=450
        )
        
        fig.update_layout(
            title=f'Relation entre {x_feature} et {y_feature}',
            xaxis_title=x_feature,
            yaxis_title=y_feature,
            coloraxis_colorbar_title='Circularité',
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

# ----- Comparaison modèles -----
elif s == "Comparaison modèles":
    with st.container():
        st.markdown('<div class="section"><div class="section-title">⚖️ Comparaison des Modèles</div>', unsafe_allow_html=True)
        
        # Données de performance
        models = ['U-Net', 'U-Net++', 'SegNet', 'DeepLabv3+']
        metrics = {
            'Dice': [0.89, 0.92, 0.85, 0.91],
            'IoU': [0.82, 0.87, 0.76, 0.85],
            'Précision': [0.91, 0.94, 0.88, 0.93],
            'Rappel': [0.86, 0.89, 0.82, 0.87],
            'Temps (ms)': [45, 62, 28, 78]
        }
        
        # Graphique radar
        st.subheader("Performance des Modèles")
        
        fig = go.Figure()
        
        for i, model in enumerate(models):
            fig.add_trace(go.Scatterpolar(
                r=[metrics['Dice'][i], metrics['IoU'][i], 
                  metrics['Précision'][i], metrics['Rappel'][i],
                  1 - metrics['Temps (ms)'][i]/100],
                theta=['Dice', 'IoU', 'Précision', 'Rappel', 'Vitesse'],
                fill='toself',
                name=model
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0.7, 1]
                )),
            showlegend=True,
            height=500,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Tableau de comparaison
        st.subheader("Métriques Détaillées")
        st.dataframe(pd.DataFrame(metrics, index=models).style.format("{:.2f}").background_gradient(cmap='Blues'))
        
        st.markdown('</div>', unsafe_allow_html=True)

# ----- Diagnostic -----
elif s == "Diagnostic":
    with st.container():
        st.markdown('<div class="section"><div class="section-title">🩺 Diagnostic Assisté</div>', unsafe_allow_html=True)
        
        st.subheader("Indicateurs Clés")
        cols = st.columns(4)
        indicators = [
            {"title": "Irrégularité", "value": "12%", "status": "normal"},
            {"title": "Densité", "value": "0.42", "status": "attention"},
            {"title": "Variation", "value": "18%", "status": "normal"},
            {"title": "Anomalies", "value": "3", "status": "alerte"}
        ]
        
        status_colors = {
            "normal": "#4CAF50",
            "attention": "#FFC107",
            "alerte": "#F44336"
        }
        
        for col, indicator in zip(cols, indicators):
            with col:
                color = status_colors[indicator["status"]]
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">{indicator['title']}</div>
                    <div class="metric-value" style="color: {color};">{indicator['value']}</div>
                    <div class="metric-delta" style="background: {color}20; color: {color};">{indicator['status'].capitalize()}</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Rapport de diagnostic
        st.subheader("Rapport d'Analyse")
        
        with st.expander("Détails du diagnostic"):
            st.markdown("""
            **Résumé des observations:**
            - La majorité des noyaux présentent une morphologie normale
            - 3 noyaux montrent des signes d'anomalie morphologique
            - La densité nucléaire est légèrement élevée (seuil d'attention)
            
            **Recommandations:**
            - Analyse complémentaire recommandée pour les noyaux marqués
            - Surveillance de l'évolution de la densité nucléaire
            - Pas d'urgence diagnostique identifiée
            """)
        
        # Carte thermique
        st.subheader("Carte Thermique des Anomalies")
        data = np.random.rand(10, 10) * 0.8
        data[3][7] = 0.95  # Anomalie
        data[7][2] = 0.92  # Anomalie
        data[5][5] = 0.97  # Anomalie
        
        fig = px.imshow(
            data, 
            color_continuous_scale='RdBu_r',
            labels=dict(x="Position X", y="Position Y", color="Score d'anomalie"),
            height=400
        )
        
        fig.update_layout(
            title='Distribution spatiale des anomalies',
            coloraxis_colorbar=dict(title='Probabilité')
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

# ----- Téléchargement -----
elif s == "Téléchargement":
    with st.container():
        st.markdown('<div class="section"><div class="section-title">💾 Export des Résultats</div>', unsafe_allow_html=True)
        
        st.subheader("Options d'Export")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="tile" style="cursor:auto;">
                <div class="tile-icon">🖼️</div>
                <div class="tile-title">Masque de Segmentation</div>
                <div class="tile-desc">Export au format PNG</div>
                <button class="stButton">Télécharger</button>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown("""
            <div class="tile" style="cursor:auto;">
                <div class="tile-icon">📊</div>
                <div class="tile-title">Caractéristiques</div>
                <div class="tile-desc">Fichier CSV des features</div>
                <button class="stButton">Télécharger</button>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown("""
            <div class="tile" style="cursor:auto;">
                <div class="tile-icon">📄</div>
                <div class="tile-title">Rapport Complet</div>
                <div class="tile-desc">PDF avec toutes les analyses</div>
                <button class="stButton">Télécharger</button>
            </div>
            """, unsafe_allow_html=True)
        
        st.subheader("Configuration de l'Export")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.selectbox("Format d'image", ["PNG", "JPEG", "TIFF"])
            st.selectbox("Résolution", ["Haute (300dpi)", "Moyenne (150dpi)", "Basse (72dpi)"])
            
        with col2:
            st.selectbox("Format des données", ["CSV", "Excel", "JSON"])
            st.checkbox("Inclure les métadonnées", value=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

# =====================
# Footer
# =====================
st.markdown("""
<div class="footer">
© 2025 Hasna Bouali - Plateforme d'Analyse Médicale Avancée | Contact: contact@medicalanalysis.ai
</div>
""", unsafe_allow_html=True)