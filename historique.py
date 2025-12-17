import streamlit as st


def log_history(text):
    """Ajouter un texte à l'historique dans st.session_state"""
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.append(text)
