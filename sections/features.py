#features
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from PIL import Image
import plotly.express as px
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns
import pandas as pd
from historique import log_history

def show():
    st.markdown("""
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

    <h1 style="display:flex; align-items:center; gap:10px;">
        <i class="fas fa-layer-group" style="color:orangered;"></i> 
        Visualisation des caractéristiques discriminantes

    </h1>
    """, unsafe_allow_html=True)    
    # Model selection
    model_choice = st.selectbox(
        "Select Model for Feature Analysis:",
        ["DeepLabv3", "SegNet", "UNet", "UNet++"]
    )
    log_history(f"🧠 Modèle choisi pour features: {model_choice}")

    # Check if features exist for this model
    feature_path = f"extracted_features/{model_choice}/"
    if not os.path.exists(feature_path):
        st.warning(f"No features found for {model_choice}")
        return
    
    # Get available layers
    items = os.listdir(feature_path)
    layers = [item for item in items if os.path.isdir(os.path.join(feature_path, item))]
    
    if not layers:
        # If no subdirectories, check for .pt files directly
        pt_files = [f for f in items if f.endswith('.pt')]
        if not pt_files:
            st.warning(f"No feature layers or files found for {model_choice}.")
            return
        else:
            # Create a default layer if files are in the root directory
            layers = ["all_layers"]
            layer_choice = "all_layers"
            layer_path = feature_path
            feature_files = pt_files
    else:
        layer_choice = st.selectbox("Select Layer:", layers)
        layer_path = os.path.join(feature_path, layer_choice)
        feature_files = [f for f in os.listdir(layer_path) if f.endswith('.pt')]
    
    if not feature_files:
        st.warning(f"No feature files found in {layer_choice}.")
        return
    
    # Visualization options
    viz_method = st.radio(
        "Visualization Method:",
        ["Feature Maps", "Feature Distribution", "Dimensionality Reduction (PCA/TSNE)", "Feature Statistics","Global Average Pooling (GAP)"]
    )
    
    # ===================== Feature Maps =====================
    if viz_method == "Feature Maps":
        sample_file = st.selectbox("Select Sample:", feature_files)
        
        try:
            features = torch.load(os.path.join(layer_path, sample_file))
            if isinstance(features, torch.Tensor):
                features = features.cpu().numpy()
            
            st.subheader(f"Feature Maps for {layer_choice} - {sample_file}")
            log_history(f"🔹 Couche choisie pour extraction de features: {layer_choice}")

            n_features = min(16, features.shape[0])
            n_cols = 4
            n_rows = (n_features + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
            axes = np.array(axes).reshape(-1)
            
            for i in range(n_features):
                feature_map = features[i]
                if feature_map.ndim == 3:  # (C,H,W)
                    feature_map = feature_map[0]
                elif feature_map.ndim != 2:
                    st.warning(f"Unexpected feature shape: {feature_map.shape}")
                    continue
                axes[i].imshow(feature_map, cmap='viridis')
                axes[i].set_title(f"Feature {i}")
                axes[i].axis('off')
            
            for j in range(n_features, len(axes)):
                axes[j].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Feature statistics
            st.subheader("Feature Statistics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Number of Features", features.shape[0])
            with col2:
                st.metric("Feature Map Height", features.shape[1] if features.ndim > 1 else "N/A")
            with col3:
                st.metric("Feature Map Width", features.shape[2] if features.ndim > 2 else "N/A")
            
            # Histogram
            st.subheader("Feature Value Distribution")
            fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
            ax_hist.hist(features.flatten(), bins=50, alpha=0.7)
            ax_hist.set_xlabel("Feature Value")
            ax_hist.set_ylabel("Frequency")
            ax_hist.set_title("Distribution of Feature Values")
            st.pyplot(fig_hist)
            
        except Exception as e:
            st.error(f"Error loading features: {str(e)}")
    
    # ===================== Feature Distribution =====================
    elif viz_method == "Feature Distribution":
        n_samples = min(10, len(feature_files))
        sample_files = st.multiselect("Select Samples:", feature_files, default=feature_files[:n_samples])
        
        if not sample_files:
            st.warning("Please select at least one sample.")
            return
        
        try:
            all_features = []
            sample_names = []
            
            for file in sample_files:
                features = torch.load(os.path.join(layer_path, file))
                if isinstance(features, torch.Tensor):
                    features = features.cpu().numpy()
                if features.ndim == 3:  # (C,H,W)
                    features = features[0]  # take first channel
                all_features.append(features.flatten())
                sample_names.append(file)
            
            # Box plot
            fig_box, ax_box = plt.subplots(figsize=(12, 6))
            ax_box.boxplot(all_features, labels=sample_names)
            ax_box.set_xticklabels(sample_names, rotation=45, ha='right')
            ax_box.set_ylabel("Feature Values")
            ax_box.set_title("Distribution of Feature Values Across Samples")
            plt.tight_layout()
            st.pyplot(fig_box)
            
            # Violin plot
            plot_data = []
            for i, features in enumerate(all_features):
                if len(features) > 1000:
                    features = np.random.choice(features, 1000, replace=False)
                plot_data.extend([(sample_names[i], val) for val in features])
            df = pd.DataFrame(plot_data, columns=['Sample', 'Value'])
            
            fig_violin, ax_violin = plt.subplots(figsize=(12, 6))
            sns.violinplot(x='Sample', y='Value', data=df, ax=ax_violin)
            ax_violin.set_xticklabels(ax_violin.get_xticklabels(), rotation=45, ha='right')
            ax_violin.set_title("Feature Value Distribution (Violin Plot)")
            plt.tight_layout()
            st.pyplot(fig_violin)
            
        except Exception as e:
            st.error(f"Error creating distribution plots: {str(e)}")
    
    # ===================== Dimensionality Reduction =====================
    elif viz_method == "Dimensionality Reduction (PCA/TSNE)":
        n_samples = min(20, len(feature_files))
        sample_files = st.multiselect("Select Samples:", feature_files, default=feature_files[:n_samples])
        
        if not sample_files:
            st.warning("Please select at least one sample.")
            return
        
        try:
            all_features = []
            sample_labels = []
            
            for file in sample_files:
                features = torch.load(os.path.join(layer_path, file))
                if isinstance(features, torch.Tensor):
                    features = features.cpu().numpy()
                if features.ndim == 3:  # (C,H,W)
                    features = features[0]  # take first channel
                flattened = features.flatten()
                if flattened.size > 1000:
                    flattened = np.random.choice(flattened, 1000, replace=False)
                all_features.append(flattened)
                sample_labels.append(file)
            
            X = np.array(all_features)
            
            reduction_method = st.selectbox("Reduction Method:", ["PCA", "t-SNE"])
            
            if reduction_method == "PCA":
                reducer = PCA(n_components=2)
                reduced_features = reducer.fit_transform(X)
                title = "PCA Visualization of Features"
            else:
                reducer = TSNE(n_components=2, perplexity=min(5, len(sample_files)-1), random_state=42)
                reduced_features = reducer.fit_transform(X)
                title = "t-SNE Visualization of Features"
            
            fig = px.scatter(
                x=reduced_features[:, 0], 
                y=reduced_features[:, 1],
                title=title,
                labels={'x': 'Component 1', 'y': 'Component 2'},
                hover_name=sample_labels
            )
            st.plotly_chart(fig)
            
            if reduction_method == "PCA":
                st.subheader("PCA Explained Variance")
                explained_variance = reducer.explained_variance_ratio_
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Component 1 Variance", f"{explained_variance[0]*100:.2f}%")
                with col2:
                    st.metric("Component 2 Variance", f"{explained_variance[1]*100:.2f}%")
            
        except Exception as e:
            st.error(f"Error in dimensionality reduction: {str(e)}")
    
    # ===================== Feature Statistics =====================
    elif viz_method == "Feature Statistics":
        n_samples = min(20, len(feature_files))
        sample_files = st.multiselect("Select Samples:", feature_files, default=feature_files[:n_samples])
        
        if not sample_files:
            st.warning("Please select at least one sample.")
            return
        
        try:
            all_means, all_stds, all_maxs, all_mins = [], [], [], []
            sample_names = []
            
            for file in sample_files:
                features = torch.load(os.path.join(layer_path, file))
                if isinstance(features, torch.Tensor):
                    features = features.cpu().numpy()
                if features.ndim == 3:  # (C,H,W)
                    features = features[0]  # take first channel
                all_means.append(features.mean())
                all_stds.append(features.std())
                all_maxs.append(features.max())
                all_mins.append(features.min())
                sample_names.append(file)
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            ax1.bar(range(len(sample_names)), all_means)
            ax1.set_title('Mean Feature Values Across Samples')
            ax1.set_xticks(range(len(sample_names)))
            ax1.set_xticklabels(sample_names, rotation=45, ha='right')
            ax1.set_ylabel('Mean Value')
            
            ax2.bar(range(len(sample_names)), all_stds)
            ax2.set_title('Feature Standard Deviation Across Samples')
            ax2.set_xticks(range(len(sample_names)))
            ax2.set_xticklabels(sample_names, rotation=45, ha='right')
            ax2.set_ylabel('Standard Deviation')
            
            ax3.bar(range(len(sample_names)), all_maxs)
            ax3.set_title('Max Feature Values Across Samples')
            ax3.set_xticks(range(len(sample_names)))
            ax3.set_xticklabels(sample_names, rotation=45, ha='right')
            ax3.set_ylabel('Max Value')
            
            ax4.bar(range(len(sample_names)), all_mins)
            ax4.set_title('Min Feature Values Across Samples')
            ax4.set_xticks(range(len(sample_names)))
            ax4.set_xticklabels(sample_names, rotation=45, ha='right')
            ax4.set_ylabel('Min Value')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.subheader("Summary Statistics")
            stats_data = {
                "Sample": sample_names,
                "Mean": all_means,
                "Std Dev": all_stds,
                "Max": all_maxs,
                "Min": all_mins
            }
            df_stats = pd.DataFrame(stats_data)
            st.dataframe(df_stats.style.format({
                "Mean": "{:.4f}",
                "Std Dev": "{:.4f}",
                "Max": "{:.4f}",
                "Min": "{:.4f}"
            }))
            
        except Exception as e:
            st.error(f"Error calculating statistics: {str(e)}")
    
        # ===================== Global Average Pooling =====================
    elif viz_method == "Global Average Pooling (GAP)":
        sample_file = st.selectbox("Select Sample:", feature_files)

        try:
            features = torch.load(os.path.join(layer_path, sample_file))
            if isinstance(features, torch.Tensor):
                features = features.cpu().numpy()

            # ⚠️ Gestion des différentes formes
            if features.ndim == 4:  # (B,C,H,W)
                features = features[0]  # garder seulement le batch 0
            if features.ndim == 3:  # (C,H,W)
                gap_features = features.mean(axis=(1, 2))  # GAP par canal
            elif features.ndim == 2:  # (H,W)
                gap_features = np.array([features.mean()])
            else:
                st.warning(f"Unexpected feature shape: {features.shape}")
                return

            st.subheader(f"Global Average Pooling for {layer_choice} - {sample_file}")

            # Barplot des valeurs GAP
            fig_gap, ax_gap = plt.subplots(figsize=(12, 5))
            ax_gap.bar(range(len(gap_features)), gap_features)
            ax_gap.set_xlabel("Feature Map Index")
            ax_gap.set_ylabel("Average Activation")
            ax_gap.set_title("Global Average Pooling (per Feature Map)")
            st.pyplot(fig_gap)

            # Statistiques GAP
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Nb Feature Maps", len(gap_features))
            with col2:
                st.metric("Mean GAP Value", f"{gap_features.mean():.4f}")
            with col3:
                st.metric("Std Dev GAP", f"{gap_features.std():.4f}")

            # Distribution des activations GAP
            fig_hist_gap, ax_hist_gap = plt.subplots(figsize=(10, 4))
            ax_hist_gap.hist(gap_features, bins=30, alpha=0.7, color="orange")
            ax_hist_gap.set_xlabel("GAP Value")
            ax_hist_gap.set_ylabel("Frequency")
            ax_hist_gap.set_title("Distribution of GAP Values Across Feature Maps")
            st.pyplot(fig_hist_gap)

        except Exception as e:
            st.error(f"Error computing GAP: {str(e)}")

    # ===================== Download Features =====================
    if st.button("Download Sample Features"):
        sample_file = feature_files[0]
        sample_features = torch.load(os.path.join(layer_path, sample_file))
        if isinstance(sample_features, torch.Tensor):
            sample_features = sample_features.cpu().numpy()
        np.save("sample_features.npy", sample_features)
        
        with open("sample_features.npy", "rb") as f:
            st.download_button(
                label="Download Features as NPY",
                data=f,
                file_name=f"sample_features_{model_choice}_{layer_choice}.npy",
                mime="application/octet-stream"
            )
