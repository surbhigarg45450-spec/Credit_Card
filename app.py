import os
import streamlit as st
import pandas as pd



st.set_page_config(
    page_title="Fraud Detection Model Results",
    page_icon="💳",
    layout="wide"
)

st.title("Fraud Detection Results Dashboard")
st.write("Results and evaluation graphs from model training on Credit Card and UPI fraud datasets.")

st.sidebar.header("Select Dataset")
page = st.sidebar.radio(
    "Choose a dataset to view:",
    ["Credit Card Fraud Detection", "UPI Fraud Detection", "Compare Both"]
)

credit_card_df = pd.DataFrame([
    {"Model": "XGBoost", "Accuracy": 0.9788, "Precision": 0.9035, "Recall": 0.4418, "F1": 0.5934, "ROC-AUC": 0.9305},
    {"Model": "Random Forest", "Accuracy": 0.9757, "Precision": 0.7052, "Recall": 0.5260, "F1": 0.6025, "ROC-AUC": 0.9180},
    {"Model": "Logistic Regression", "Accuracy": 0.9152, "Precision": 0.2296, "Recall": 0.6044, "F1": 0.3327, "ROC-AUC": 0.8630},
    {"Model": "SVM", "Accuracy": 0.9222, "Precision": 0.2446, "Recall": 0.5853, "F1": 0.3450, "ROC-AUC": 0.8617},
    {"Model": "Decision Tree", "Accuracy": 0.9476, "Precision": 0.3162, "Recall": 0.4278, "F1": 0.3636, "ROC-AUC": 0.8188}
]).set_index("Model")

upi_df = pd.DataFrame([
    {"Model": "XGBoost", "ROC-AUC": 0.8910, "PR-AUC": 0.1641, "Accuracy": 0.8646, "Precision": 0.0583, "Recall": 0.7439, "F1": 0.1081, "Recall@5%FPR": 0.5394, "Train time (s)": 5.4},
    {"Model": "Logistic Regression", "ROC-AUC": 0.8844, "PR-AUC": 0.1441, "Accuracy": 0.8065, "Precision": 0.0446, "Recall": 0.8105, "F1": 0.0846, "Recall@5%FPR": 0.5195, "Train time (s)": 3.3},
    {"Model": "SVM (Linear)", "ROC-AUC": 0.8844, "PR-AUC": 0.1435, "Accuracy": 0.8081, "Precision": 0.0449, "Recall": 0.8096, "F1": 0.0851, "Recall@5%FPR": 0.5190, "Train time (s)": 14.7},
    {"Model": "Random Forest", "ROC-AUC": 0.8760, "PR-AUC": 0.1347, "Accuracy": 0.8888, "Precision": 0.0635, "Recall": 0.6609, "F1": 0.1159, "Recall@5%FPR": 0.4914, "Train time (s)": 23.3},
    {"Model": "Decision Tree", "ROC-AUC": 0.8297, "PR-AUC": 0.0655, "Accuracy": 0.7563, "Precision": 0.0340, "Recall": 0.7688, "F1": 0.0651, "Recall@5%FPR": 0.3617, "Train time (s)": 12.4}
]).set_index("Model")

if page == "Credit Card Fraud Detection":
    st.header("Credit Card Fraud Detection")
    st.caption("Notebook: `modeling_smote_models_simple.ipynb`")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Display Options")
    show_table = st.sidebar.checkbox("Performance Metrics Table", value=True)
    show_roc = st.sidebar.checkbox("ROC Curve", value=True)
    show_cm = st.sidebar.checkbox("Confusion Matrices", value=True)
    show_bar = st.sidebar.checkbox("Model Comparison Bar Chart", value=True)
    show_smote = st.sidebar.checkbox("Class Distribution (SMOTE)", value=True)

    if show_table:
        st.subheader("1. Model Performance Table")
        st.dataframe(credit_card_df, use_container_width=True)
        st.markdown("<br>", unsafe_allow_html=True)

    if show_roc:
        st.subheader("2. ROC Curve")
        roc_img = "extracted_assets/credit_card_cell_10_out_0.png"
        if os.path.exists(roc_img):
            st.image(roc_img, caption="ROC Curve from modeling_smote_models_simple.ipynb", use_container_width=True)
        else:
            st.warning("ROC curve image not found.")
        st.markdown("<br>", unsafe_allow_html=True)

    if show_cm:
        st.subheader("3. Confusion Matrices")
        cm_img = "extracted_assets/credit_card_cell_11_out_0.png"
        if os.path.exists(cm_img):
            st.image(cm_img, caption="Confusion Matrices from modeling_smote_models_simple.ipynb", use_container_width=True)
        else:
            st.warning("Confusion matrix image not found.")
        st.markdown("<br>", unsafe_allow_html=True)

    if show_bar:
        st.subheader("4. Model Comparison on Test Data")
        bar_img = "extracted_assets/credit_card_cell_9_out_0.png"
        if os.path.exists(bar_img):
            st.image(bar_img, caption="Model Comparison from modeling_smote_models_simple.ipynb", use_container_width=True)
        else:
            st.warning("Bar chart image not found.")
        st.markdown("<br>", unsafe_allow_html=True)

    if show_smote:
        st.subheader("5. Class Distribution Before and After SMOTE")
        smote_img = "extracted_assets/credit_card_cell_6_out_0.png"
        if os.path.exists(smote_img):
            st.image(smote_img, caption="SMOTE Resampling from modeling_smote_models_simple.ipynb", use_container_width=True)
        else:
            st.warning("SMOTE distribution image not found.")

elif page == "UPI Fraud Detection":
    st.header("UPI Fraud Detection")
    st.caption("Notebook: `upi_model_training.ipynb`")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Display Options")
    show_table_upi = st.sidebar.checkbox("Performance Metrics Table", value=True)
    show_roc_upi = st.sidebar.checkbox("ROC Curves", value=True)
    show_cm_upi = st.sidebar.checkbox("Confusion Matrices", value=True)
    show_bar_upi = st.sidebar.checkbox("Model Comparison Bar Chart", value=True)

    if show_table_upi:
        st.subheader("1. Model Performance Table")
        st.dataframe(upi_df, use_container_width=True)
        st.markdown("<br>", unsafe_allow_html=True)

    if show_roc_upi:
        st.subheader("2. ROC Curves")
        roc_upi_img = "extracted_assets/upi_cell_5_out_0.png"
        if os.path.exists(roc_upi_img):
            st.image(roc_upi_img, caption="ROC Curves from upi_model_training.ipynb", use_container_width=True)
        else:
            st.warning("ROC curves image not found.")
        st.markdown("<br>", unsafe_allow_html=True)

    if show_cm_upi:
        st.subheader("3. Confusion Matrices")
        cm_upi_img = "extracted_assets/upi_cell_8_out_0.png"
        if os.path.exists(cm_upi_img):
            st.image(cm_upi_img, caption="Confusion Matrices from upi_model_training.ipynb", use_container_width=True)
        else:
            st.warning("Confusion matrix image not found.")
        st.markdown("<br>", unsafe_allow_html=True)

    if show_bar_upi:
        st.subheader("4. Model Comparison")
        bar_upi_img = "extracted_assets/upi_cell_6_out_0.png"
        if os.path.exists(bar_upi_img):
            st.image(bar_upi_img, caption="Model Comparison from upi_model_training.ipynb", use_container_width=True)
        else:
            st.warning("Bar chart image not found.")


elif page == "Compare Both":
    st.header("Summary: Credit Card vs UPI Model Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Credit Card Fraud (`modeling_smote_models_simple.ipynb`)")
        st.dataframe(credit_card_df, use_container_width=True)
        st.image("extracted_assets/credit_card_cell_10_out_0.png", caption="Credit Card ROC Curve", use_container_width=True)
        st.image("extracted_assets/credit_card_cell_9_out_0.png", caption="Credit Card Model Comparison", use_container_width=True)

    with col2:
        st.subheader("UPI Fraud (`upi_model_training.ipynb`)")
        st.dataframe(upi_df, use_container_width=True)
        st.image("extracted_assets/upi_cell_5_out_0.png", caption="UPI ROC Curves", use_container_width=True)
        st.image("extracted_assets/upi_cell_6_out_0.png", caption="UPI Model Comparison", use_container_width=True)
