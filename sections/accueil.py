#accueil.py
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import json
import os
import glob

def show():
    # Charger les résultats d'évaluation
    results_path = "results_metrics.json"
    
    # Vérifier si le fichier de résultats existe
    if not os.path.exists(results_path):
        st.error("""
        ❌ Les données d'évaluation des modèles ne sont pas disponibles.
        
        Veuillez d'abord exécuter le script d'évaluation pour générer les métriques de performance.
        
        **Comment procéder :**
        1. Exécutez le script `calcul_metrics.py`
        2. Assurez-vous que les modèles sont entraînés et sauvegardés dans le dossier `trained_models/`
        3. Les résultats seront automatiquement sauvegardés dans `results_metrics.json`
        """)
        return  # Arrêter l'exécution de la fonction
    
    # Charger les résultats réels
    with open(results_path, 'r') as f:
        metrics_data = json.load(f)
    
    # Début de la section
    st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

<div class="section"> 
    <div class="section-title">
        <i class="fas fa-home" style="margin-right:10px; color:#004080;"></i> 
        Tableau de Bord
    </div> 
    <div style="text-align:center; margin:20px 0 30px; font-size:18px; line-height:1.6;">
        Bienvenue sur la plateforme d'analyse avancée pour la segmentation sémantique 
        et l'extraction de caractéristiques discriminantes des noyaux dans les images médicales.
        Cette application permet de visualiser, analyser et diagnostiquer les structures nucléaires 
        avec une précision inégalée.
    </div>
</div>
""", unsafe_allow_html=True)

    
    # Modèles de segmentation
    st.subheader("🔬 Modèles de Segmentation")
    col1, col2, col3, col4 = st.columns(4)
    
    models = {
    "UNet": "Architecture classique utilisée en segmentation médicale, sa structure en U permet une localisation précise grâce aux connexions skip.",
    "UNet++": "Extension améliorée de U-Net intégrant des chemins denses et imbriqués afin de mieux capturer les caractéristiques multi-échelles complexes.",
    "SegNet": "Réseau encodeur-décodeur efficace qui réutilise les indices de pooling pour reconstruire des cartes précises avec moins de calculs nécessaires.",
    "DeepLabv3": "Modèle puissant exploitant la convolution atrous et l’ASPP pour capturer le contexte global ainsi que les structures détaillées complexes."
}
    
    # Vérifier quels modèles ont été évalués
    available_models = {name: desc for name, desc in models.items() if name in metrics_data}
    
    if not available_models:
        st.warning("Aucun modèle n'a été évalué. Veuillez exécuter le script d'évaluation.")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Afficher les modèles disponibles
    cols = [col1, col2, col3, col4]
    for i, (model_name, desc) in enumerate(available_models.items()):
        if i < len(cols):  # S'assurer qu'on ne dépasse pas le nombre de colonnes
            with cols[i]:
                st.markdown(f"""
                    <div class="tile">
                        <div class="tile-icon">🧠</div>
                        <div class="tile-title">{model_name}</div>
                        <div class="tile-desc">{desc}</div>
                    </div>
                    """, unsafe_allow_html=True)
    
    # Graphique comparatif des performances
    st.subheader("📊 Comparaison des Performances")
    
    # Préparer les données pour le graphique comparatif
    model_names = list(available_models.keys())
    dice_scores = [metrics_data[name]["Dice"] for name in model_names]
    iou_scores = [metrics_data[name]["IoU"] for name in model_names]
    precision_scores = [metrics_data[name]["Precision"] for name in model_names]
    recall_scores = [metrics_data[name]["Recall"] for name in model_names]
    
    # Créer un graphique radar pour comparer toutes les métriques
    fig_radar = go.Figure()
    
    for i, model_name in enumerate(model_names):
        fig_radar.add_trace(go.Scatterpolar(
            r=[dice_scores[i], iou_scores[i], precision_scores[i], recall_scores[i], dice_scores[i]],
            theta=['Dice', 'IoU', 'Precision', 'Recall', 'Dice'],
            fill='toself',
            name=model_name
        ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title=dict(
        text='Comparaison des métriques par modèle (Radar)',
        x=0.5,        # centre horizontal
        xanchor='center'
    ),
        height=500
    )
    
    st.plotly_chart(fig_radar, use_container_width=True)
    
    # Graphique en barres pour comparer les Dice Scores
    fig_bar = go.Figure([go.Bar(x=model_names, y=dice_scores, marker_color="#6EE8B9",width=0.1 )])
    fig_bar.update_layout(
        title=dict(
        text='Comparaison des Dice Scores',
        x=0.5,          # position horizontale du titre (0.5 = centre)
        xanchor='center' # ancrage au centre
        ),
        xaxis_title='Modèles',
        yaxis_title='Dice Score',
        yaxis=dict(range=[0, 1]),
        
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    if st.session_state.show_details:

        # Afficher les métriques détaillées pour chaque modèle
        for model_name in available_models:
            st.subheader(f"📋 Métriques Détaillées - {model_name}")
            
            model_metrics = metrics_data[model_name]
            
            # Créer des colonnes pour les métriques
            metric_cols = st.columns(5)
            
            metrics_to_show = [
                ("Dice Score", f"{model_metrics['Dice']:.3f}", "#4CAF50"),
                ("IoU", f"{model_metrics['IoU']:.3f}", "#2196F3"),
                ("Precision", f"{model_metrics['Precision']:.3f}", "#FF9800"),
                ("Recall", f"{model_metrics['Recall']:.3f}", "#F44336"),
                ("F1 Score", f"{model_metrics['F1']:.3f}", "#9C27B0")
            ]
            
            for col, (title, value, color) in zip(metric_cols, metrics_to_show):
                with col:
                    st.markdown(f"""
                    <div class="metric-card" style="border-left: 4px solid {color};">
                        <div class="metric-title">{title}</div>
                        <div class="metric-value" style="color: {color};">{value}</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Graphique d'évolution des performances (basé sur les données d'entraînement si disponibles)
            st.subheader(f"📈 Évolution des Performances - {model_name}")
            
            # Essayer de charger les données d'historique d'entraînement
            history_files = glob.glob(f"history_{model_name}.json")
            
            if history_files:
                # Charger le dernier fichier d'historique
                latest_history = max(history_files, key=os.path.getctime)
                with open(latest_history, 'r') as f:
                    history_data = json.load(f)
                
                # Créer le graphique d'évolution
                fig = go.Figure()
                
                # Ajouter les courbes d'entraînement et de validation si disponibles
                if 'train_dice' in history_data and 'val_dice' in history_data:
                    epochs = list(range(1, len(history_data['train_dice']) + 1))
                    
                    fig.add_trace(go.Scatter(x=epochs, y=history_data['train_dice'], 
                                            mode='lines+markers', name='Train Dice', 
                                            line=dict(color="#54d219", width=2)))
                    
                    fig.add_trace(go.Scatter(x=epochs, y=history_data['val_dice'], 
                                            mode='lines+markers', name='Validation Dice', 
                                            line=dict(color="#0da130", width=2)))
                    
                    if 'train_iou' in history_data and 'val_iou' in history_data:
                        fig.add_trace(go.Scatter(x=epochs, y=history_data['train_iou'], 
                                                mode='lines+markers', name='Train IoU', 
                                                line=dict(color="#f59949", width=2)))
                        
                        fig.add_trace(go.Scatter(x=epochs, y=history_data['val_iou'], 
                                                mode='lines+markers', name='Validation IoU', 
                                                line=dict(color="#dd7b12", width=2)))
                    
                    fig.update_layout(
                        height=400,
                         title=dict(
                            text=f'Progression de {model_name} pendant l\'entraînement',
                            x=0.5,          # position horizontale du titre (0.5 = centre)
                            xanchor='center' # ancrage au centre
                        ),
                        xaxis_title='Époques',
                        yaxis_title='Score',
                        template='plotly_white',
                        hovermode='x unified',
                        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Les données d'historique d'entraînement ne contiennent pas les métriques nécessaires.")
            else:
                st.info("Les données d'historique d'entraînement ne sont pas disponibles pour ce modèle.")
        
    # Fin de la section
    st.markdown('</div>', unsafe_allow_html=True)