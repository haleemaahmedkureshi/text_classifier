# STREAMLIT APP

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import gensim.downloader as api

# -
st.set_page_config(page_title="Text Classifier", layout="wide")

st.title("Text Classification App")
st.markdown("TF-IDF | Word2Vec | GloVe")

# LOAD MODELS
@st.cache_resource
def load_models():
    models = {}

    try:
        models['tfidf'] = pickle.load(open("tfidf.pkl", "rb"))
        models['tfidf_model'] = pickle.load(open("model_tfidf.pkl", "rb"))
    except:
        st.warning("TF-IDF model not found")

    try:
        models['w2v'] = pickle.load(open("w2v_model.pkl", "rb"))
        models['w2v_model'] = pickle.load(open("model_w2v.pkl", "rb"))
    except:
        st.warning("Word2Vec model not found")

    try:
        models['glove'] = api.load("glove-wiki-gigaword-50")
        models['glove_model'] = pickle.load(open("model_glove.pkl", "rb"))
    except:
        st.warning("GloVe model not found")

    return models

models = load_models()

#  PREPROCESS
def preprocess(text):
    return str(text).lower()

# FEATURE FUNCTIONS 
def w2v_features(text, model):
    words = text.split()
    vecs = [model.wv[w] for w in words if w in model.wv]
    return np.mean(vecs, axis=0) if len(vecs) > 0 else np.zeros(100)

def glove_features(text, model):
    words = text.split()
    vecs = [model[w] for w in words if w in model]
    return np.mean(vecs, axis=0) if len(vecs) > 0 else np.zeros(50)

# TABS 
tab1, tab2 = st.tabs(["📂 Upload Dataset", "✍️ Single Text"])


# 📂 TAB 1 - DATASET

with tab1:
    file = st.file_uploader("Upload CSV ", type=["csv"])
    st.warning("⚠️ Model supports Fake vs Real classification.")

    if file:
        df = pd.read_csv(file)

        st.write("Columns:", list(df.columns))

        text_col = st.selectbox("Input Column", df.columns)
        label_col = st.selectbox("Label Column", df.columns)

        df = df.dropna(subset=[text_col, label_col])
        df['processed'] = df[text_col].apply(preprocess)

        model_choice = st.selectbox(
            "Choose Model",
            ["TF-IDF", "Word2Vec", "GloVe"]
        )

        # -------- TF-IDF --------
        if model_choice == "TF-IDF" and 'tfidf' in models:
            X = models['tfidf'].transform(df['processed'])
            preds = models['tfidf_model'].predict(X)

        # -------- Word2Vec --------
        elif model_choice == "Word2Vec" and 'w2v' in models:
            X = np.array([w2v_features(t, models['w2v']) for t in df['processed']])
            preds = models['w2v_model'].predict(X)

        # -------- GloVe --------
        elif model_choice == "GloVe" and 'glove' in models:
            X = np.array([glove_features(t, models['glove']) for t in df['processed']])
            preds = models['glove_model'].predict(X)

        else:
            st.error("Selected model not available")
            st.stop()

        df['Prediction'] = preds

        # -------- RESULTS --------
        st.subheader("Results")
        st.dataframe(df.head(15))

        # -------- ACCURACY --------
        correct = (df['Prediction'].astype(str) == df[label_col].astype(str)).sum()
        total = len(df)
        acc = (correct / total) * 100

        col1, col2, col3 = st.columns(3)

        col1.metric("Total", total)
        col2.metric("Correct", correct)
        col3.metric("Accuracy", f"{acc:.2f}%")


# ✍️ TAB 2 - SINGLE TEXT

with tab2:
    text = st.text_area("Enter text")

    model_choice = st.selectbox(
        "Choose Model",
        ["TF-IDF", "Word2Vec", "GloVe"],
        key="single"
    )

    if st.button("Predict"):
        text_p = preprocess(text)

        if model_choice == "TF-IDF":
            X = models['tfidf'].transform([text_p])
            pred = models['tfidf_model'].predict(X)[0]

        elif model_choice == "Word2Vec":
            X = np.array([w2v_features(text_p, models['w2v'])])
            pred = models['w2v_model'].predict(X)[0]

        elif model_choice == "GloVe":
            X = np.array([glove_features(text_p, models['glove'])])
            pred = models['glove_model'].predict(X)[0]

        st.success(f"Prediction: {pred}")

# FOOTER
st.markdown("---")
st.markdown("Built with Streamlit | NLP Project")