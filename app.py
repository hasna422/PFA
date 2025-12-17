import streamlit as st
import streamlit as st
from sections import accueil, segmentation, features, comparaison, analyse, telechargement
# =====================
# Page config
# =====================
st.set_page_config(
    page_title="Segmentation Sémantique ",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded"
)
# =====================
# CSS global amélioré
# =====================
with open("assets/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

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
# Header amélioré
# =====================
st.markdown("""
<div class="header">
    <div style="font-size:42px; margin-bottom:10px;">🧬 SEGMENTATION SÉMANTIQUE DES NOYAUX MÉDICAUX</div>
    <div style="font-size:20px; opacity:0.9;">Extraction automatique de caractéristiques discriminantes et analyse avancée</div>
</div>
""", unsafe_allow_html=True)


# Initialisation des paramètres si non existants
params = {
    "theme": "light",
    "threshold": 0.5,
    "min_size": 50,
    "show_details": True,
    "export_results": False
}

for key, value in params.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Sidebar paramètres
# =====================
with st.sidebar:
    st.title("⚙️ Paramètres")

    # Thème
    st.session_state.theme = st.selectbox(
        "Choisir le thème",
        ["light", "beige"],
        index=["light", "beige"].index(st.session_state.theme)
    )

    st.markdown("---")
    st.subheader("🔍 Options d'analyse")
    st.session_state.threshold = st.slider(
        "Seuil de segmentation",
        0.1, 1.0,
        value=st.session_state.threshold
    )
    st.session_state.min_size = st.slider(
        "Taille minimale des objets",
        10, 500,
        value=st.session_state.min_size
    )

    st.markdown("---")
    st.subheader("📊 Métriques")
    st.session_state.show_details = st.checkbox(
        "Afficher les détails",
        value=st.session_state.show_details
    )
    st.session_state.export_results = st.checkbox(
        "Exporter les résultats",
        value=st.session_state.export_results
    )

# =====================
if st.session_state.theme == "light":
    st.markdown("""
    <style>
    .st-emotion-cache-14vh5up{
     background-color: #eaf1f7;
 
    }
    .st-emotion-cache-4rsbii {
        background-color: #eaf1f7;
    
    }
    </style>
    """, unsafe_allow_html=True)

elif st.session_state.theme == "beige":
    st.markdown("""
    <style>
    ..st-emotion-cache-14vh5up{
        background-color: #FFFFEC;
        
    }
    .st-emotion-cache-1ffuo7c{
        background-color: #FFFFEC;
    }
    .st-emotion-cache-4rsbii {
        background-color: #FFFFEC;
        
    }
    </style>
    """, unsafe_allow_html=True)


# =====================
# Navbar horizontale
# =====================
import streamlit as st

# Configuration des sections avec leurs fonctions
SECTIONS = {
    "Accueil": accueil.show,
    "Segmentation": segmentation.show,
    "Features": features.show,
    "Comparaison modèles": comparaison.show,
    "Analyse de features": analyse.show,
    "Téléchargement": telechargement.show,
}

# Initialisation de la session state
if "selected_section" not in st.session_state:
    st.session_state.selected_section = "Accueil"

# Création de la navbar avec des boutons Streamlit
with st.container():
    cols = st.columns(len(SECTIONS))
    
    for i, (section_name, section_func) in enumerate(SECTIONS.items()):
        with cols[i]:
            # Utiliser seulement le texte sans icônes
            if st.button(section_name, 
                         key=f"nav_{section_name}", 
                         use_container_width=True):
                st.session_state.selected_section = section_name

# Appliquer les classes CSS après le rendu
st.markdown(f"""
<script>
// Fonction pour égaliser la hauteur des boutons
function equalizeButtonHeights() {{
    const buttons = document.querySelectorAll('.stButton > button');
    let maxHeight = 0;
    
    // Trouver la hauteur maximale
    buttons.forEach(button => {{
        if (button.offsetHeight > maxHeight) maxHeight = button.offsetHeight;
    }});
    
    // Appliquer la hauteur maximale à tous les boutons
    buttons.forEach(button => {{
        button.style.height = maxHeight + 'px';
    }});
}}

// Exécuter après le chargement de la page
window.addEventListener('load', equalizeButtonHeights);
window.addEventListener('resize', equalizeButtonHeights);

// Marquer le bouton actif
setTimeout(function() {{
    const buttons = document.querySelectorAll('.stButton > button');
    buttons.forEach(button => {{
        if (button.textContent.includes('{st.session_state.selected_section}')) {{
            button.style.fontWeight = 'bold';
            button.style.borderBottom = '2px solid #FF4B4B';
            button.style.backgroundColor = '#f0f0f0';
        }}
    }});
}}, 100);
</script>
""", unsafe_allow_html=True)

# Affichage de la section active
if st.session_state.selected_section in SECTIONS:
    SECTIONS[st.session_state.selected_section]()
    
    


