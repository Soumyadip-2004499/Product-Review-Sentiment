"""
Streamlit Web Interface: Product Review Sentiment Analysis
==========================================================
A minimal, clean academic web application for real-time sentiment prediction
using a trained LSTM deep learning model.

Features:
- Loads pre-trained LSTM model & Tokenizer from disk.
- Accepts raw user reviews and handles edge cases (empty, whitespace).
- Displays predicted sentiment (Positive / Negative).
- Displays model confidence score with a clear academic explanation.
- Displays review word count and length category (Short / Medium / Long).
"""

import os
import re
import json
import pickle
import numpy as np
import streamlit as st

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences
except (ImportError, ModuleNotFoundError, AttributeError):
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras
    import keras as tf
    from keras.preprocessing.sequence import pad_sequences


# ============================================================================
# 1. TEXT CLEANING (CONSISTENT WITH TRAINING PIPELINE)
# ============================================================================

def clean_text(text: str) -> str:
    """Cleans raw review text while preserving negation words."""
    if not isinstance(text, str):
        return ""

    text = re.sub(r"<.*?>", " ", text)
    contractions = {
        r"can\'t": "can not",
        r"won\'t": "will not",
        r"n\'t": " not",
        r"\'re": " are",
        r"\'s": " is",
        r"\'d": " would",
        r"\'ll": " will",
        r"\'t": " not",
        r"\'ve": " have",
        r"\'m": " am",
    }
    for pattern, replacement in contractions.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


# ============================================================================
# 2. MODEL & ARTIFACT CACHING
# ============================================================================

@st.cache_resource
def load_artifacts():
    """
    Loads saved LSTM model, Tokenizer, configuration metadata, and baseline model.
    Cached so model is loaded once upon startup.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')

    # Load configuration
    config_path = os.path.join(models_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        config = {
            'max_len': 50,
            'length_boundaries': {'short_max': 11, 'medium_max': 21}
        }

    # Load Tokenizer
    tok_path = os.path.join(models_dir, 'tokenizer.pickle')
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"Tokenizer not found at {tok_path}. Please run train.py first.")
    with open(tok_path, 'rb') as f:
        tokenizer = pickle.load(f)

    # Load LSTM model (.keras or .h5)
    model_keras_path = os.path.join(models_dir, 'lstm_sentiment_model.keras')
    model_h5_path = os.path.join(models_dir, 'lstm_sentiment_model.h5')

    load_fn = tf.keras.models.load_model if hasattr(tf, 'keras') else keras.models.load_model
    if os.path.exists(model_keras_path):
        model = load_fn(model_keras_path)
    elif os.path.exists(model_h5_path):
        model = load_fn(model_h5_path)
    else:
        raise FileNotFoundError("LSTM model file not found in models/ directory.")

    # Optionally load baseline model and vectorizer for quick comparison
    baseline_clf = None
    baseline_vec = None
    clf_path = os.path.join(models_dir, 'logistic_model.pickle')
    vec_path = os.path.join(models_dir, 'tfidf_vectorizer.pickle')
    if os.path.exists(clf_path) and os.path.exists(vec_path):
        with open(clf_path, 'rb') as f:
            baseline_clf = pickle.load(f)
        with open(vec_path, 'rb') as f:
            baseline_vec = pickle.load(f)

    return model, tokenizer, config, baseline_clf, baseline_vec


# ============================================================================
# 3. STREAMLIT USER INTERFACE
# ============================================================================

def main():
    st.set_page_config(
        page_title="Product Review Sentiment Analysis (LSTM)",
        page_icon="📝",
        layout="centered"
    )

    # Header section
    st.title("Product Review Sentiment Analysis")
    st.markdown(
        "A lightweight NLP application powered by a **Long Short-Term Memory (LSTM)** neural network. "
        "Classifies Amazon product reviews as **Positive** or **Negative** and analyzes review length characteristics."
    )
    st.markdown("---")

    # Load artifacts
    try:
        model, tokenizer, config, baseline_clf, baseline_vec = load_artifacts()
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        st.info("Please train the model first by executing: `python train.py`")
        return

    max_len = config.get('max_len', 50)
    boundaries = config.get('length_boundaries', {'short_max': 11, 'medium_max': 21})
    short_max = boundaries.get('short_max', 11)
    medium_max = boundaries.get('medium_max', 21)

    # Sample reviews for quick evaluation
    sample_reviews = {
        "Sample 1 (Positive)": "Absolutely fantastic magazine! Great articles, beautiful photography, and delivered on time.",
        "Sample 2 (Negative)": "Terrible customer service. Ordered six months ago and never received a single issue. Total waste of money.",
        "Sample 3 (Short Positive)": "Love it! Highly recommend.",
        "Sample 4 (Short Negative)": "All ads. Terrible waste of paper."
    }

    selected_sample = st.selectbox("Select a quick sample review (optional):", ["-- Write your own review --"] + list(sample_reviews.keys()))
    default_text = "" if selected_sample == "-- Write your own review --" else sample_reviews[selected_sample]

    # Input text box
    user_input = st.text_area(
        label="Enter Product Review Text:",
        value=default_text,
        height=130,
        placeholder="Type or paste an Amazon product review here..."
    )

    # Predict button
    if st.button("Predict Sentiment", type="primary"):
        # Validate input
        raw_text = user_input.strip()
        if not raw_text:
            st.warning("Please enter review text before clicking Predict.")
            return

        # 1. Calculate word count and length category
        word_count = len(raw_text.split())
        if word_count <= short_max:
            length_category = "Short"
            length_badge = f"Short (<= {short_max} words)"
        elif word_count <= medium_max:
            length_category = "Medium-length"
            length_badge = f"Medium ({short_max + 1} - {medium_max} words)"
        else:
            length_category = "Long"
            length_badge = f"Long (>= {medium_max + 1} words)"

        # 2. Preprocess text
        cleaned = clean_text(raw_text)
        if not cleaned:
            st.warning("The input does not contain meaningful alphanumeric words.")
            return

        # 3. Convert to sequence and pad
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=max_len, padding='pre', truncating='pre')

        # 4. Predict with LSTM
        pred_prob = float(model.predict(padded, verbose=0)[0][0])
        is_positive = pred_prob >= 0.5
        predicted_sentiment = "Positive" if is_positive else "Negative"

        # Calculate confidence score (distance from decision boundary at 0.5)
        # For positive: pred_prob; For negative: 1 - pred_prob
        confidence = pred_prob if is_positive else (1.0 - pred_prob)

        # 5. Display Results
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)
        with col1:
            if is_positive:
                st.success(f"### Predicted: **Positive**")
            else:
                st.error(f"### Predicted: **Negative**")
        with col2:
            st.metric(
                label="Model Confidence Score",
                value=f"{confidence * 100:.2f}%"
            )

        # Confidence interpretation box
        st.info(
            f"**Confidence Explanation:** The model produced an internal raw sigmoid score of **{pred_prob:.4f}** "
            f"(threshold = 0.50). This score represents the mathematical activation level of the output neuron "
            f"indicating model certainty on this review, rather than a guaranteed empirical probability."
        )

        # Review length analysis box
        st.markdown("#### Review Length Analysis")
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.write(f"**Word Count:** {word_count} words")
        with col_w2:
            st.write(f"**Length Category:** {length_badge}")

        # Baseline comparison expander
        if baseline_clf is not None and baseline_vec is not None:
            with st.expander("Compare with Baseline Model (TF-IDF + Logistic Regression)"):
                base_tfidf = baseline_vec.transform([cleaned])
                base_pred = baseline_clf.predict(base_tfidf)[0]
                base_prob = baseline_clf.predict_proba(base_tfidf)[0]
                base_sent = "Positive" if base_pred == 1 else "Negative"
                base_conf = base_prob[1] if base_pred == 1 else base_prob[0]

                st.write(f"- **Baseline Prediction:** {base_sent}")
                st.write(f"- **Baseline Confidence Score:** {base_conf * 100:.2f}%")
                st.write(f"- **Preprocessed Tokens:** `{cleaned}`")

    st.markdown("---")
    st.caption("Academic Mini-Project | NLP & LSTM Sentiment Classification | Cleanlab Amazon Reviews Dataset")


if __name__ == '__main__':
    main()
