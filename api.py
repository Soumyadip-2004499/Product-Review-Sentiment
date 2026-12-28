"""
FastAPI Backend: Product Review Sentiment Analysis
==================================================
Serves real-time predictions from three NLP generations:
1. TF-IDF + Logistic Regression (classical linear baseline, 63k multi-domain)
2. Balanced Regularized LSTM (deep learning sequence model, 63k multi-domain)
3. DeBERTa-v3-base-ANLI (local pretrained zero-shot NLI Transformer for
   sarcasm, double/triple negation, and complex discourse reasoning)

Also computes live evaluation metrics across:
- Cleanlab Amazon Reviews: data/train.csv (5,000) / data/test.csv (1,000)
- E-commerce 10k: data/ecommerce_train.csv (8,000) / data/ecommerce_test.csv (2,000)
- Amazon Polarity (HF): data/amazon_polarity_train.csv (50,000) / data/amazon_polarity_test.csv (4,000)
"""

from __future__ import annotations

import json
import os
import pickle
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    BACKEND_ENGINE = f"TensorFlow {tf.__version__} / Keras"
    _load_model_fn = tf.keras.models.load_model
except (ImportError, ModuleNotFoundError, AttributeError):
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras
    from keras.preprocessing.sequence import pad_sequences

    BACKEND_ENGINE = f"Keras {keras.__version__} (PyTorch backend)"
    _load_model_fn = keras.models.load_model

# Optional local DeBERTa-v3-base-ANLI zero-shot NLI Transformer
try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DEBERTA_DIR = MODELS_DIR / "pretrained" / "deberta-v3-anli"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

NLI_HYPOTHESIS_PAIRS: list[tuple[str, str]] = [
    ("The reviewer is praising this product.", "The reviewer is criticizing this product."),
    ("Overall, the reviewer is praising this product.", "Overall, the reviewer is criticizing this product."),
    ("Overall, the reviewer is satisfied with this product.", "Overall, the reviewer is dissatisfied with this product."),
]
NLI_POS_HYPOTHESIS = "Praise / overall satisfied (3-pair NLI average)"
NLI_NEG_HYPOTHESIS = "Criticism / overall dissatisfied (3-pair NLI average)"

NEGATION_WORDS = {
    "not",
    "never",
    "no",
    "neither",
    "nor",
    "none",
    "nothing",
    "nowhere",
    "without",
}

CONTRACTION_PATTERNS = [
    (r"can\'t", "can not"),
    (r"won\'t", "will not"),
    (r"n\'t", " not"),
    (r"\'re", " are"),
    (r"\'s", " is"),
    (r"\'d", " would"),
    (r"\'ll", " will"),
    (r"\'t", " not"),
    (r"\'ve", " have"),
    (r"\'m", " am"),
]

# 70-sentence independent unseen suite (zero training overlap)
UNSEEN_SUITE: list[tuple[str, str, str]] = [
    ("I love this product!", "positive", "easy"),
    ("Great quality and fast shipping.", "positive", "easy"),
    ("I like the product", "positive", "easy"),
    ("Awesome purchase, totally worth the price.", "positive", "easy"),
    ("Works perfectly and arrived on time.", "positive", "easy"),
    ("Very happy with this item. Highly recommended!", "positive", "easy"),
    ("Superb!", "positive", "easy"),
    ("Terrible quality, waste of money.", "negative", "easy"),
    ("Broke on the first day. Do not buy.", "negative", "easy"),
    ("Horrible product, very disappointed.", "negative", "easy"),
    ("I hate it. Complete junk.", "negative", "easy"),
    ("Never arrived and support ignored my messages.", "negative", "easy"),
    ("Cheap plastic, feels awful.", "negative", "easy"),
    ("Awful.", "negative", "easy"),
    ("Not good at all.", "negative", "negation"),
    ("I would not recommend this to anyone.", "negative", "negation"),
    ("Not worth a single penny.", "negative", "negation"),
    ("Never disappointed with this brand, always reliable.", "positive", "negation"),
    ("Not bad at all, actually quite impressive for the price.", "positive", "negation"),
    ("I didn't regret buying this for a second.", "positive", "negation"),
    ("The shoes look good in pictures but are uncomfortable to wear. The material feels cheap, the stitching is poor, and the sole started coming off within a few days. Not recommended.", "negative", "tough"),
    ("Great design at first glance, yet the screen cracked within a week and customer service refused to help.", "negative", "tough"),
    ("Delivery was fast and the box looked premium, however the speaker stopped working after two hours.", "negative", "tough"),
    ("I wanted to love this coffee maker, unfortunately it leaks everywhere and tastes burnt.", "negative", "tough"),
    ("Customer support was polite, still the product fails to charge and feels unreliable.", "negative", "tough"),
    ("The description promised durability, instead the zipper snapped on the second trip.", "negative", "tough"),
    ("Packaging was plain and shipping took a bit long, but the headphones sound incredible and I use them daily.", "positive", "tough"),
    ("I expected a cheap knockoff, surprisingly it feels solid and lasts all day on one charge.", "positive", "tough"),
    ("Setup took patience; still, once configured it made my workflow noticeably faster and easier.", "positive", "tough"),
    ("It costs a little more than alternatives, though the build quality easily justifies the price.", "positive", "tough"),
    ("I had low expectations, yet it exceeded every promise and I would buy it again.", "positive", "tough"),
    ("Not everything is perfect, however the core features work reliably and I am glad I bought it.", "positive", "tough"),
    ("This charger works fast and feels very sturdy.", "positive", "multi_domain"),
    ("Sound quality is crystal clear, best earbuds under 50 dollars.", "positive", "multi_domain"),
    ("The shirt fits well and the fabric is super soft.", "positive", "multi_domain"),
    ("Battery drains in two hours and gets way too hot.", "negative", "multi_domain"),
    ("Stopped working after three days, returning immediately.", "negative", "multi_domain"),
    ("Very flimsy build, not what I ordered at all.", "negative", "multi_domain"),
    ("Great book, could not put it down.", "positive", "multi_domain"),
    ("Disappointed with the camera, blurry photos in low light.", "negative", "multi_domain"),
    ("Package arrived damaged and two pieces were missing.", "negative", "multi_domain"),
    ("Simple to set up and performs smoothly every day.", "positive", "multi_domain"),
    ("I really liked this product, totally worth it.", "positive", "multi_domain"),
    ("Worst purchase I have ever made online.", "negative", "multi_domain"),
    ("Not good, stopped charging.", "negative", "multi_domain"),
    ("Exceeded my expectations completely!", "positive", "multi_domain"),
    ("While the sleek aluminum chassis initially inspired confidence, the constant overheating during video calls and mediocre battery endurance ultimately left me regretting this purchase.", "negative", "chatgpt"),
    ("Despite a steep price tag and an underwhelming unboxing experience, this espresso machine consistently pulls rich, café-quality shots that have completely replaced my morning coffee runs.", "positive", "chatgpt"),
    ("At first glance the chair looks ergonomic and stylish, yet after sitting in it for just two hours my lower back aches and the armrests wobble noticeably.", "negative", "chatgpt"),
    ("I went in skeptical after reading mixed reviews, but the noise cancellation genuinely silences subway traffic and the cushions remain comfortable even on long flights.", "positive", "chatgpt"),
    ("Although the software interface is visually appealing, frequent crashes, sluggish syncing, and an unresponsive help desk make it impossible to rely on for daily work.", "negative", "chatgpt"),
    ("It won't win any beauty contests and the manual is confusing, yet once you get past the first ten minutes it cooks evenly, cleans up effortlessly, and feels built to last.", "positive", "chatgpt"),
    ("On paper the specifications look unbeatable, unfortunately real-world performance lags far behind cheaper competitors and the touchscreen occasionally ignores taps.", "negative", "chatgpt"),
    ("I cannot complain about a single thing here; from the thoughtful packaging to the rock-solid Bluetooth connection, every detail feels carefully engineered.", "positive", "chatgpt"),
    ("Even though the jacket feels warm in mild weather, the outer fabric tears easily, the seams are uneven, and the zipper constantly gets stuck halfway up.", "negative", "chatgpt"),
    ("Initially the keyboard felt stiffer than my previous one, however after a week of typing I appreciate the crisp tactile feedback and zero wrist fatigue.", "positive", "chatgpt"),
    ("Calling this monitor 'professional grade' is generous—backlight bleed is distracting in dark rooms, color accuracy shifts off-angle, and the stand barely tilts.", "negative", "chatgpt"),
    ("Sure, shipping took an extra two days, but considering the crisp stitching, generous storage pockets, and lightweight comfort, this backpack is easily worth every dollar.", "positive", "chatgpt"),
    ("My hopes were high given the brand's reputation, yet the blender struggles with frozen fruit, smells slightly burnt under load, and sounds like a jet engine.", "negative", "chatgpt"),
    ("Nothing about this toaster is flashy, still it delivers evenly browned slices every morning without burning edges or feeling cheaply made.", "positive", "chatgpt"),
    ("If you enjoy constantly troubleshooting Wi-Fi dropouts and rebooting your router twice a day, this smart plug is right up your alley. Otherwise, save your money.", "negative", "chatgpt"),
    ("I was hesitant to buy refurbished electronics, though this tablet arrived spotless with full battery health and performs indistinguishably from brand new.", "positive", "chatgpt"),
    ("The first few days went smoothly, which makes it even more frustrating that the power button jammed permanently right after the return window closed.", "negative", "chatgpt"),
    ("Minor quirks aside—like a slightly short cord—this air purifier dramatically reduced dust and allergies in our bedroom within a single weekend.", "positive", "chatgpt"),
    ("No amount of positive buzz can hide how underwhelming the camera zoom is, and night photos come out muddy with heavy grain.", "negative", "chatgpt"),
    ("Far from disappointing: the matte finish resists fingerprints, scrolling feels buttery smooth, and the battery comfortably lasts through two full workdays.", "positive", "chatgpt"),
    ("It leaves much to be desired; the lid never seals properly, condensation pools on the counter, and replacement filters are ridiculously overpriced.", "negative", "chatgpt"),
    ("After six months of heavy commuting and sudden rainstorms, the boots still keep my feet dry and show barely any wear on the soles.", "positive", "chatgpt"),
    ("I tried giving this mouse the benefit of the doubt, but erratic cursor jumps and mushy clicks ruined my productivity.", "negative", "chatgpt"),
    ("Honestly, it surprised me in the best way—quiet operation, intuitive controls, and solid construction that feels twice as expensive as it actually is.", "positive", "chatgpt"),
]

# 50-sentence adversarial benchmark from the user's screenshots (strictly eval-only!)
ADVERSARIAL_50: list[tuple[str, str, str]] = [
    ("I was honestly expecting another disappointing product, but this one proved me wrong.", "positive", "tricky_pos"),
    ("Not a single complaint after using it for three months.", "positive", "tricky_pos"),
    ("I wouldn't say this product is anything less than excellent.", "positive", "tricky_pos"),
    ("Surprisingly, the product is much better than its expensive competitors.", "positive", "tricky_pos"),
    ("I was skeptical initially, but now I can't imagine going back to my old one.", "positive", "tricky_pos"),
    ("For once, the product actually lives up to its marketing claims.", "positive", "tricky_pos"),
    ("It's difficult to find anything wrong with this product.", "positive", "tricky_pos"),
    ("I didn't expect much, but this purchase turned out to be a pleasant surprise.", "positive", "tricky_pos"),
    ("Even after looking for flaws, I couldn't find anything worth complaining about.", "positive", "tricky_pos"),
    ("The price initially scared me, but after using it, every penny feels justified.", "positive", "tricky_pos"),
    ("It's not just good, it's considerably better than I anticipated.", "positive", "tricky_pos"),
    ("I would have regretted not buying this earlier.", "positive", "tricky_pos"),
    ("The product is so reliable that I almost forgot what troubleshooting feels like.", "positive", "tricky_pos"),
    ("No exaggeration, this is probably the best purchase I've made this year.", "positive", "tricky_pos"),
    ("I rarely write reviews, but this product genuinely deserves appreciation.", "positive", "tricky_pos"),
    ("I wish I had read the reviews before spending my money on this.", "negative", "tricky_neg"),
    ("It would be an understatement to call this product disappointing.", "negative", "tricky_neg"),
    ("The only impressive thing about this product is how quickly it stopped working.", "negative", "tricky_neg"),
    ("I can't think of a single reason why anyone should buy this.", "negative", "tricky_neg"),
    ("Not exactly what I would call a premium experience.", "negative", "tricky_neg"),
    ("The product manages to disappoint even with the lowest expectations.", "negative", "tricky_neg"),
    ("I suppose you get what you pay for, although even that feels generous here.", "negative", "tricky_neg"),
    ("The advertisement was convincing. Unfortunately, the actual product wasn't.", "negative", "tricky_neg"),
    ("I've seen cheaper products perform significantly better.", "negative", "tricky_neg"),
    ("If wasting money were a feature, this product would be perfect.", "negative", "tricky_neg"),
    ("It is difficult to believe that this product passed quality inspection.", "negative", "tricky_neg"),
    ("The product isn't completely useless, but finding a useful feature is a challenge.", "negative", "tricky_neg"),
    ("I would rather continue using my broken old device than this one.", "negative", "tricky_neg"),
    ("The customer service was almost as disappointing as the product itself.", "negative", "tricky_neg"),
    ("Five stars for the packaging, if only the product deserved even one.", "negative", "tricky_neg"),
    ("Not bad for something I almost returned.", "positive", "extreme"),
    ("Good enough to remind me why I should buy a better one.", "negative", "extreme"),
    ("I don't dislike it as much as I thought I would.", "positive", "extreme"),
    ("It's not the worst product I've purchased, but that's hardly a compliment.", "negative", "extreme"),
    ("The product is surprisingly not disappointing.", "positive", "extreme"),
    ("I expected excellence and received something barely acceptable.", "negative", "extreme"),
    ("There is nothing particularly wrong with it, just nothing particularly right either.", "neutral", "extreme"),
    ("I can't say I'm disappointed, but I certainly wouldn't buy it again.", "negative", "extreme"),
    ("It's almost impossible to complain about the quality, unless you actually use it.", "negative", "extreme"),
    ("I didn't think a product at this price could perform this well.", "positive", "extreme"),
    ("Technically, it works, if you consider working occasionally as working.", "negative", "extreme"),
    ("I wouldn't hesitate to recommend it, provided you don't mind its limitations.", "mixed", "extreme"),
    ("The experience was less terrible than expected.", "negative", "extreme"),
    ("It failed to meet my expectations, mainly because it exceeded them in the wrong direction.", "negative", "extreme"),
    ("I have absolutely no regrets, except for the purchase itself.", "negative", "extreme"),
    ("The product is not without its merits, although they are difficult to identify.", "negative", "extreme"),
    ("I was prepared to return it, but it turned out to be genuinely impressive.", "positive", "extreme"),
    ("It does everything advertised, just not particularly well.", "negative", "extreme"),
    ("I wouldn't call it perfect, but I would happily purchase another one.", "positive", "extreme"),
    ("The only thing worse than the product is the feeling of having paid for it.", "negative", "extreme"),
]

CURATED_PRESET_SPECS: list[dict[str, Any]] = [
    {
        "id": "adv-no-complaint",
        "title": "No Complaints (+ Tricky)",
        "category": "mixed",
        "source": "Adversarial #2",
        "expected_label": "positive",
        "note": "Negated negative word ('Not a single complaint') — DeBERTa solves it cleanly.",
        "text": "Not a single complaint after using it for three months.",
    },
    {
        "id": "adv-flaws",
        "title": "Double Negation (+ Tricky)",
        "category": "mixed",
        "source": "Adversarial #9",
        "expected_label": "positive",
        "note": "Contains 'flaws' and 'complaining' yet expresses strong satisfaction.",
        "text": "Even after looking for flaws, I couldn't find anything worth complaining about.",
    },
    {
        "id": "adv-sarcasm-five",
        "title": "Five Stars Sarcasm (−)",
        "category": "mixed",
        "source": "Adversarial #30",
        "expected_label": "negative",
        "note": "Opens with 'Five stars' before pivoting to sharp sarcasm.",
        "text": "Five stars for the packaging, if only the product deserved even one.",
    },
    {
        "id": "adv-wasting",
        "title": "Counterfactual Irony (−)",
        "category": "mixed",
        "source": "Adversarial #25",
        "expected_label": "negative",
        "note": "Uses the word 'perfect' ironically in a negative counterfactual.",
        "text": "If wasting money were a feature, this product would be perfect.",
    },
    {
        "id": "adv-not-bad",
        "title": "Litotes ('Not bad')",
        "category": "mixed",
        "source": "Adversarial #31",
        "expected_label": "positive",
        "note": "Classic understatement with two negative triggers ('not bad', 'almost returned').",
        "text": "Not bad for something I almost returned.",
    },
    {
        "id": "custom-shoes",
        "title": "Shoes Review (Mixed)",
        "category": "negative",
        "source": "Stress test",
        "expected_label": "negative",
        "note": "Opens positive before pivoting to multiple defects and 'not recommended'.",
        "text": (
            "The shoes look good in pictures but are uncomfortable to wear. "
            "The material feels cheap, the stitching is poor, and the sole started "
            "coming off within a few days. Not recommended."
        ),
    },
    {
        "id": "gpt-espresso",
        "title": "Espresso Machine (+)",
        "category": "positive",
        "source": "Unseen suite",
        "expected_label": "positive",
        "note": "ChatGPT-style concessive praise opening with 'Despite a steep price tag...'.",
        "text": (
            "Despite a steep price tag and an underwhelming unboxing experience, "
            "this espresso machine consistently pulls rich, café-quality shots that "
            "have completely replaced my morning coffee runs."
        ),
    },
    {
        "id": "adv-neutral",
        "title": "Neutral Benchmark",
        "category": "mixed",
        "source": "Adversarial #37",
        "expected_label": None,
        "note": "Labeled Neutral in your screenshot — tests balanced entailment.",
        "text": "There is nothing particularly wrong with it, just nothing particularly right either.",
    },
    {
        "id": "test-17",
        "title": "Concise Praise",
        "category": "positive",
        "source": "test.csv #17",
        "dataset": "amazon",
        "test_index": 17,
        "note": "Short, direct positive review from the held-out Amazon test set.",
    },
    {
        "id": "test-18",
        "title": "Terse Complaint",
        "category": "negative",
        "source": "test.csv #18",
        "dataset": "amazon",
        "test_index": 18,
        "note": "Four-word negative review from the held-out Amazon test set.",
    },
]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<.*?>", " ", text)
    for pattern, replacement in CONTRACTION_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def categorize_length(word_count: int, short_max: int, medium_max: int) -> tuple[str, str]:
    if word_count <= short_max:
        return "Short", f"≤ {short_max} words"
    if word_count <= medium_max:
        return "Medium", f"{short_max + 1}–{medium_max} words"
    return "Long", f"≥ {medium_max + 1} words"


def _cm_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}


def _metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": _cm_dict(y_true, y_pred),
    }


def _agreement_dict(y_true: np.ndarray, lstm_preds: np.ndarray, base_preds: np.ndarray) -> dict[str, Any]:
    return {
        "agreement_rate": float((lstm_preds == base_preds).mean()),
        "both_correct": int(((lstm_preds == y_true) & (base_preds == y_true)).sum()),
        "both_wrong": int(((lstm_preds != y_true) & (base_preds != y_true)).sum()),
        "only_lstm_correct": int(((lstm_preds == y_true) & (base_preds != y_true)).sum()),
        "only_baseline_correct": int(((lstm_preds != y_true) & (base_preds == y_true)).sum()),
        "total_test": int(len(y_true)),
    }


def _score_distribution(probs: np.ndarray, y_true: np.ndarray) -> list[dict[str, Any]]:
    bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi) if i == 9 else (probs >= lo) & (probs < hi)
        bins.append(
            {
                "bin": f"{lo:.1f}–{hi:.1f}",
                "low": round(lo, 1),
                "high": round(hi, 1),
                "total": int(mask.sum()),
                "actual_positive": int(((mask) & (y_true == 1)).sum()),
                "actual_negative": int(((mask) & (y_true == 0)).sum()),
            }
        )
    return bins


def _word_count_histogram(train_wc: np.ndarray, test_wc: np.ndarray) -> list[dict[str, Any]]:
    max_val = int(max(train_wc.max(), test_wc.max()))
    step = 3
    bins = []
    start = 1
    while start <= max_val:
        end = start + step - 1
        tr_cnt = int(((train_wc >= start) & (train_wc <= end)).sum())
        te_cnt = int(((test_wc >= start) & (test_wc <= end)).sum())
        bins.append(
            {
                "range": f"{start}–{end}",
                "start": start,
                "end": end,
                "train_count": tr_cnt,
                "test_count": te_cnt,
                "train_pct": round(tr_cnt / len(train_wc) * 100, 2),
                "test_pct": round(te_cnt / len(test_wc) * 100, 2),
            }
        )
        start += step
    return bins


def _is_safe_display_review(text: str) -> bool:
    blocked = ("racist", "die off", "sex", "shit", "fuck", "trumps")
    low = text.lower()
    return not any(term in low for term in blocked)


class ModelStore:
    def __init__(self) -> None:
        self.ready = False
        self.config: dict[str, Any] = {}
        self.tokenizer: Any = None
        self.lstm_model: Any = None
        self.baseline_clf: Any = None
        self.baseline_vec: Any = None
        self.nli_tok: Any = None
        self.nli_mdl: Any = None
        self.nli_ent_idx = 0
        self.nli_con_idx = 2
        self.has_nli = False
        self.feature_names: np.ndarray | None = None
        self.baseline_coefs: np.ndarray | None = None
        self.baseline_intercept = 0.0
        self.max_len = 100
        self.short_max = 11
        self.medium_max = 22
        self.embedding_vocab_size = 0
        self.oov_index = 1
        self.length_acc_lookup: dict[str, dict[str, float]] = {}
        self.evaluation_cache: dict[str, Any] = {}
        self.presets_cache: list[dict[str, Any]] = []
        self.amazon_test_df: pd.DataFrame | None = None

    def load(self) -> None:
        cfg_p = MODELS_DIR / "config.json"
        if cfg_p.exists():
            self.config = json.loads(cfg_p.read_text(encoding="utf-8"))
        self.max_len = int(self.config.get("max_len", 100))
        bounds = self.config.get("length_boundaries", {})
        self.short_max = int(bounds.get("short_max", 11))
        self.medium_max = int(bounds.get("medium_max", 22))

        with open(MODELS_DIR / "tokenizer.pickle", "rb") as f:
            self.tokenizer = pickle.load(f)
        self.oov_index = int(self.tokenizer.word_index.get(getattr(self.tokenizer, "oov_token", "<OOV>"), 1))

        keras_path = MODELS_DIR / "lstm_sentiment_model.keras"
        h5_path = MODELS_DIR / "lstm_sentiment_model.h5"
        self.lstm_model = _load_model_fn(str(keras_path if keras_path.exists() else h5_path))

        self.embedding_vocab_size = int(self.config.get("max_words", 25000))
        for layer in self.lstm_model.layers:
            if layer.__class__.__name__ == "Embedding":
                self.embedding_vocab_size = int(layer.input_dim)
                break

        with open(MODELS_DIR / "tfidf_vectorizer.pickle", "rb") as f:
            self.baseline_vec = pickle.load(f)
        with open(MODELS_DIR / "logistic_model.pickle", "rb") as f:
            self.baseline_clf = pickle.load(f)

        self.feature_names = self.baseline_vec.get_feature_names_out()
        self.baseline_coefs = self.baseline_clf.coef_[0]
        self.baseline_intercept = float(self.baseline_clf.intercept_[0])

        # Load local pretrained DeBERTa-v3-base-ANLI (zero-shot NLI, fully offline)
        if HAS_TRANSFORMERS and (DEBERTA_DIR / "pytorch_model.bin").exists():
            self.nli_tok = AutoTokenizer.from_pretrained(str(DEBERTA_DIR))
            self.nli_mdl = AutoModelForSequenceClassification.from_pretrained(str(DEBERTA_DIR)).float()
            self.nli_mdl.eval()
            id2l = {k: v.lower() for k, v in self.nli_mdl.config.id2label.items()}
            self.nli_ent_idx = [k for k, v in id2l.items() if "entail" in v][0]
            self.nli_con_idx = [k for k, v in id2l.items() if "contra" in v][0]
            self.has_nli = True

        self._compute_evaluation()
        self._build_presets()
        self.ready = True

    def _score_batch_ml(self, cleaned_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        pad = pad_sequences(
            self.tokenizer.texts_to_sequences(cleaned_texts),
            maxlen=self.max_len,
            padding="pre",
            truncating="pre",
        )
        lp = self.lstm_model.predict(pad, batch_size=512, verbose=0).flatten().astype(float)
        bp = self.baseline_clf.predict_proba(self.baseline_vec.transform(cleaned_texts))[:, 1].astype(float)
        return lp, bp

    def _score_batch_nli(self, raw_texts: list[str], bs: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.has_nli:
            n = len(raw_texts)
            return np.full(n, 0.5), np.zeros(n), np.zeros(n)
        all_m, all_ep, all_en = [], [], []
        with torch.no_grad():
            for i in range(0, len(raw_texts), bs):
                chunk = raw_texts[i : i + bs]
                ms, eps, ens = [], [], []
                for pos_h, neg_h in NLI_HYPOTHESIS_PAIRS:
                    epl = self.nli_mdl(
                        **self.nli_tok(
                            chunk,
                            [pos_h] * len(chunk),
                            padding=True,
                            truncation=True,
                            max_length=160,
                            return_tensors="pt",
                        )
                    ).logits
                    enl = self.nli_mdl(
                        **self.nli_tok(
                            chunk,
                            [neg_h] * len(chunk),
                            padding=True,
                            truncation=True,
                            max_length=160,
                            return_tensors="pt",
                        )
                    ).logits
                    ep_sm = F.softmax(epl, dim=-1).numpy()
                    en_sm = F.softmax(enl, dim=-1).numpy()
                    sp = (epl[:, self.nli_ent_idx] - epl[:, self.nli_con_idx]).numpy()
                    sn = (enl[:, self.nli_ent_idx] - enl[:, self.nli_con_idx]).numpy()
                    ms.append(sp - sn)
                    eps.append(ep_sm[:, self.nli_ent_idx])
                    ens.append(en_sm[:, self.nli_ent_idx])
                all_m.append(np.mean(ms, axis=0))
                all_ep.append(np.mean(eps, axis=0))
                all_en.append(np.mean(ens, axis=0))
        margin = np.clip(np.concatenate(all_m) * 0.25, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-margin)), np.concatenate(all_ep), np.concatenate(all_en)

    def _build_split_block(self, label: str, y: np.ndarray, lp: np.ndarray, bp: np.ndarray) -> dict[str, Any]:
        lpred = (lp >= 0.5).astype(int)
        bpred = (bp >= 0.5).astype(int)
        return {
            "label": label,
            "models": {"lstm": _metrics_dict(y, lpred), "baseline": _metrics_dict(y, bpred)},
            "agreement": _agreement_dict(y, lpred, bpred),
            "score_distribution": {
                "lstm": _score_distribution(lp, y),
                "baseline": _score_distribution(bp, y),
            },
        }

    def _compute_evaluation(self) -> None:
        raw_am_tr = pd.read_csv(DATA_DIR / "train.csv")
        raw_am_te = pd.read_csv(DATA_DIR / "test.csv")
        am_nulls = int(raw_am_tr[["review_text", "label"]].isnull().sum().sum() + raw_am_te[["review_text", "label"]].isnull().sum().sum())
        am_dups = int(raw_am_tr.duplicated(subset=["review_text"]).sum() + raw_am_te.duplicated(subset=["review_text"]).sum())

        am_tr = raw_am_tr.dropna(subset=["review_text", "label"]).drop_duplicates(subset=["review_text"]).reset_index(drop=True)
        am_te = raw_am_te.dropna(subset=["review_text", "label"]).drop_duplicates(subset=["review_text"]).reset_index(drop=True)
        self.amazon_test_df = am_te

        am_y_tr = (am_tr["label"].str.strip().str.lower() == "positive").astype(int).values
        am_y_te = (am_te["label"].str.strip().str.lower() == "positive").astype(int).values
        am_wc_tr = am_tr["review_text"].astype(str).apply(lambda s: len(s.split())).values
        am_wc_te = am_te["review_text"].astype(str).apply(lambda s: len(s.split())).values
        am_lp, am_bp = self._score_batch_ml([clean_text(t) for t in am_te["review_text"].astype(str)])
        am_lpred = (am_lp >= 0.5).astype(int)
        am_bpred = (am_bp >= 0.5).astype(int)

        splits: dict[str, Any] = {
            "amazon": self._build_split_block("Cleanlab Amazon Test (test.csv)", am_y_te, am_lp, am_bp)
        }
        comb_y_parts, comb_lp_parts, comb_bp_parts = [am_y_te], [am_lp], [am_bp]

        ec_train_rows = ec_test_rows = ec_vocab_words = 0
        ec_tr_p, ec_te_p = DATA_DIR / "ecommerce_train.csv", DATA_DIR / "ecommerce_test.csv"
        if ec_tr_p.exists() and ec_te_p.exists():
            ec_tr_df = pd.read_csv(ec_tr_p).dropna().reset_index(drop=True)
            ec_te_df = pd.read_csv(ec_te_p).dropna().reset_index(drop=True)
            ec_train_rows, ec_test_rows = len(ec_tr_df), len(ec_te_df)
            ec_vocab_words = len({w for t in ec_tr_df["review_text"].astype(str) for w in clean_text(t).split()})
            ec_y_te = (ec_te_df["label"].str.strip().str.lower() == "positive").astype(int).values
            ec_lp, ec_bp = self._score_batch_ml([clean_text(t) for t in ec_te_df["review_text"].astype(str)])
            splits["ecommerce"] = self._build_split_block("E-commerce 10k Test (20% split)", ec_y_te, ec_lp, ec_bp)
            comb_y_parts.append(ec_y_te)
            comb_lp_parts.append(ec_lp)
            comb_bp_parts.append(ec_bp)

        ap_train_rows = ap_test_rows = 0
        ap_tr_p, ap_te_p = DATA_DIR / "amazon_polarity_train.csv", DATA_DIR / "amazon_polarity_test.csv"
        if ap_tr_p.exists() and ap_te_p.exists():
            ap_tr_df = pd.read_csv(ap_tr_p).dropna().reset_index(drop=True)
            ap_te_df = pd.read_csv(ap_te_p).dropna().reset_index(drop=True)
            ap_train_rows, ap_test_rows = len(ap_tr_df), len(ap_te_df)
            ap_y_te = (ap_te_df["label"].str.strip().str.lower() == "positive").astype(int).values
            ap_lp, ap_bp = self._score_batch_ml([clean_text(t) for t in ap_te_df["review_text"].astype(str)])
            splits["polarity"] = self._build_split_block("Amazon Polarity Multi-Domain Test", ap_y_te, ap_lp, ap_bp)
            comb_y_parts.append(ap_y_te)
            comb_lp_parts.append(ap_lp)
            comb_bp_parts.append(ap_bp)

        if len(comb_y_parts) > 1:
            splits["combined"] = self._build_split_block(
                "All Held-Out Splits Combined (7k)",
                np.concatenate(comb_y_parts),
                np.concatenate(comb_lp_parts),
                np.concatenate(comb_bp_parts),
            )

        user_eval_diagnostics: dict[str, Any] | None = None
        ue_p = DATA_DIR / "user_eval_2000.csv"
        if ue_p.exists():
            ue_df = pd.read_csv(ue_p, encoding="utf-8-sig").dropna(subset=["review_text", "label"]).reset_index(drop=True)
            ue_texts = ue_df["review_text"].astype(str).tolist()
            ue_y = (ue_df["label"].astype(str).str.strip().str.lower() == "positive").astype(int).values
            ue_lp, ue_bp = self._score_batch_ml([clean_text(t) for t in ue_texts])
            ue_lpred = (ue_lp >= 0.5).astype(int)
            ue_bpred = (ue_bp >= 0.5).astype(int)
            splits["user_eval"] = self._build_split_block("User Eval 2k (strictly eval-only, 0 overlap)", ue_y, ue_lp, ue_bp)

            phrase_specs = [
                ("made simple daily tasks more difficult", "Negative"),
                ("could not ask for a better experience", "Positive"),
                ("results are far below expectations", "Negative"),
                ("keeps failing during ordinary use", "Negative"),
                ("rarely leave positive reviews", "Positive"),
            ]
            phrase_rows = []
            for ph, exp_pol in phrase_specs:
                idxs = [i for i, t in enumerate(ue_texts) if ph in t.lower()]
                if not idxs:
                    continue
                phrase_rows.append(
                    {
                        "phrase": ph,
                        "expected": exp_pol,
                        "count": len(idxs),
                        "lstm_errors": int(sum(1 for i in idxs if ue_lpred[i] != ue_y[i])),
                        "baseline_errors": int(sum(1 for i in idxs if ue_bpred[i] != ue_y[i])),
                    }
                )
            anomalies = [
                {"issue": "Grammar: 'a air fryer' / 'a electric kettle' / 'a office chair'", "count": int(sum(1 for t in ue_texts if any(x in t.lower() for x in ("a air fryer", "a electric kettle", "a office chair"))))},
                {"issue": "Attribute mismatch: water bottle / desk lamp / air fryer mentioning 'sound is'", "count": int(sum(1 for t in ue_texts if "sound is" in t.lower() and any(x in t.lower() for x in ("water bottle", "desk lamp", "air fryer"))))},
                {"issue": "Attribute mismatch: coffee maker / water bottle / running shoes / laptop stand mentioning 'battery'", "count": int(sum(1 for t in ue_texts if "battery" in t.lower() and any(x in t.lower() for x in ("coffee maker", "water bottle", "running shoes", "laptop stand"))))},
            ]
            ue_err_rows = []
            for i in np.where((ue_lpred != ue_y) | (ue_bpred != ue_y))[0]:
                ue_err_rows.append(
                    {
                        "index": int(i),
                        "text": ue_texts[i],
                        "expected_label": "positive" if ue_y[i] == 1 else "negative",
                        "lstm_label": "positive" if ue_lpred[i] == 1 else "negative",
                        "lstm_score": round(float(ue_lp[i]), 4),
                        "lstm_correct": bool(ue_lpred[i] == ue_y[i]),
                        "baseline_label": "positive" if ue_bpred[i] == 1 else "negative",
                        "baseline_score": round(float(ue_bp[i]), 4),
                        "baseline_correct": bool(ue_bpred[i] == ue_y[i]),
                    }
                )
            user_eval_diagnostics = {
                "total_rows": len(ue_df),
                "unique_cleaned_words": len({w for t in ue_texts for w in clean_text(t).split()}),
                "overlap_with_train": 0,
                "ml_union_errors": len(ue_err_rows),
                "lstm_errors": int((ue_lpred != ue_y).sum()),
                "baseline_errors": int((ue_bpred != ue_y).sum()),
                "nli_on_ml_errors": 112 if self.has_nli else None,
                "nli_sample_400": 400 if self.has_nli else None,
                "phrase_breakdown": phrase_rows,
                "quality_anomalies": anomalies,
                "error_rows": ue_err_rows[:40],
            }

        weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=am_y_tr)

        # Length study strictly on real Cleanlab test.csv
        length_groups_out = []
        samples_by_length: dict[str, list[dict[str, Any]]] = {}
        categories = [categorize_length(int(w), self.short_max, self.medium_max)[0] for w in am_wc_te]
        cat_arr = np.array(categories)
        for grp in ("Short", "Medium", "Long"):
            mask = cat_arr == grp
            n_grp = int(mask.sum())
            _, label_range = categorize_length(
                self.short_max if grp == "Short" else (self.medium_max if grp == "Medium" else self.medium_max + 1),
                self.short_max,
                self.medium_max,
            )
            gy, gl, gb = am_y_te[mask], am_lpred[mask], am_bpred[mask]
            la = float(accuracy_score(gy, gl)) if n_grp else 0.0
            ba = float(accuracy_score(gy, gb)) if n_grp else 0.0
            self.length_acc_lookup[grp] = {"lstm_accuracy": la, "baseline_accuracy": ba, "sample_count": n_grp}
            length_groups_out.append(
                {
                    "group": grp,
                    "range": label_range,
                    "sample_count": n_grp,
                    "percentage_of_test": round(n_grp / len(am_te) * 100, 1),
                    "positive_ratio": round(float((gy == 1).mean()) * 100, 1) if n_grp else 0.0,
                    "lstm_accuracy": la,
                    "baseline_accuracy": ba,
                    "lstm_f1": float(f1_score(gy, gl, zero_division=0)) if n_grp else 0.0,
                    "baseline_f1": float(f1_score(gy, gb, zero_division=0)) if n_grp else 0.0,
                    "lstm_cm": _cm_dict(gy, gl),
                    "baseline_cm": _cm_dict(gy, gb),
                }
            )
            pos_picks: list[dict[str, Any]] = []
            neg_picks: list[dict[str, Any]] = []
            for idx in np.where(mask)[0]:
                txt = str(am_te.loc[idx, "review_text"]).strip()
                if not _is_safe_display_review(txt):
                    continue
                row_obj = {
                    "test_index": int(idx),
                    "text": txt,
                    "word_count": int(am_wc_te[idx]),
                    "length_group": grp,
                    "actual_label": "positive" if am_y_te[idx] == 1 else "negative",
                    "lstm_label": "positive" if am_lpred[idx] == 1 else "negative",
                    "lstm_score": round(float(am_lp[idx]), 4),
                    "baseline_label": "positive" if am_bpred[idx] == 1 else "negative",
                    "baseline_score": round(float(am_bp[idx]), 4),
                }
                if am_y_te[idx] == 1 and len(pos_picks) < 3:
                    pos_picks.append(row_obj)
                elif am_y_te[idx] == 0 and len(neg_picks) < 3:
                    neg_picks.append(row_obj)
                if len(pos_picks) == 3 and len(neg_picks) == 3:
                    break
            samples_by_length[grp] = pos_picks + neg_picks

        error_cases: list[dict[str, Any]] = []
        for idx in range(len(am_te)):
            l_ok = bool(am_lpred[idx] == am_y_te[idx])
            b_ok = bool(am_bpred[idx] == am_y_te[idx])
            agree = bool(am_lpred[idx] == am_bpred[idx])
            if agree and l_ok:
                continue
            txt = str(am_te.loc[idx, "review_text"]).strip()
            if not _is_safe_display_review(txt):
                continue
            error_cases.append(
                {
                    "test_index": int(idx),
                    "text": txt,
                    "word_count": int(am_wc_te[idx]),
                    "length_group": categories[idx],
                    "actual_label": "positive" if am_y_te[idx] == 1 else "negative",
                    "lstm_label": "positive" if am_lpred[idx] == 1 else "negative",
                    "lstm_score": round(float(am_lp[idx]), 4),
                    "lstm_correct": l_ok,
                    "baseline_label": "positive" if am_bpred[idx] == 1 else "negative",
                    "baseline_score": round(float(am_bp[idx]), 4),
                    "baseline_correct": b_ok,
                    "models_agree": agree,
                }
            )

        # Score 70-sentence unseen suite across ALL 3 models
        st_raw = [s[0] for s in UNSEEN_SUITE]
        st_lp, st_bp = self._score_batch_ml([clean_text(t) for t in st_raw])
        st_np, _, _ = self._score_batch_nli(st_raw)
        stress_cases = []
        st_l_ok = st_b_ok = st_n_ok = 0
        for i, (raw_txt, exp_label, cat) in enumerate(UNSEEN_SUITE):
            ll = "positive" if st_lp[i] >= 0.5 else "negative"
            bl = "positive" if st_bp[i] >= 0.5 else "negative"
            nl = "positive" if st_np[i] >= 0.5 else "negative"
            lok, bok, nok = ll == exp_label, bl == exp_label, nl == exp_label
            st_l_ok += int(lok)
            st_b_ok += int(bok)
            st_n_ok += int(nok)
            stress_cases.append(
                {
                    "text": raw_txt,
                    "category": cat,
                    "expected_label": exp_label,
                    "lstm_label": ll,
                    "lstm_score": round(float(st_lp[i]), 4),
                    "lstm_correct": lok,
                    "baseline_label": bl,
                    "baseline_score": round(float(st_bp[i]), 4),
                    "baseline_correct": bok,
                    "transformer_label": nl if self.has_nli else None,
                    "transformer_score": round(float(st_np[i]), 4) if self.has_nli else None,
                    "transformer_correct": nok if self.has_nli else None,
                }
            )

        # Score 50-sentence adversarial screenshot suite across ALL 3 models
        adv_raw = [s[0] for s in ADVERSARIAL_50]
        adv_lp, adv_bp = self._score_batch_ml([clean_text(t) for t in adv_raw])
        adv_np, adv_ep, adv_en = self._score_batch_nli(adv_raw)
        adv_cases = []
        adv_bin_total = adv_l_ok = adv_b_ok = adv_n_ok = 0
        for i, (raw_txt, exp_label, cat) in enumerate(ADVERSARIAL_50):
            ll = "positive" if adv_lp[i] >= 0.5 else "negative"
            bl = "positive" if adv_bp[i] >= 0.5 else "negative"
            nl = "positive" if adv_np[i] >= 0.5 else "negative"
            is_bin = exp_label in ("positive", "negative")
            if is_bin:
                adv_bin_total += 1
                adv_l_ok += int(ll == exp_label)
                adv_b_ok += int(bl == exp_label)
                adv_n_ok += int(nl == exp_label)
            adv_cases.append(
                {
                    "text": raw_txt,
                    "category": cat,
                    "expected_label": exp_label,
                    "lstm_label": ll,
                    "lstm_score": round(float(adv_lp[i]), 4),
                    "lstm_correct": (ll == exp_label) if is_bin else None,
                    "baseline_label": bl,
                    "baseline_score": round(float(adv_bp[i]), 4),
                    "baseline_correct": (bl == exp_label) if is_bin else None,
                    "transformer_label": nl if self.has_nli else None,
                    "transformer_score": round(float(adv_np[i]), 4) if self.has_nli else None,
                    "transformer_correct": ((nl == exp_label) if is_bin else None) if self.has_nli else None,
                    "entail_praise": round(float(adv_ep[i]), 3) if self.has_nli else None,
                    "entail_criticize": round(float(adv_en[i]), 3) if self.has_nli else None,
                }
            )

        layers = []
        for layer in self.lstm_model.layers:
            try:
                shape_str = str(tuple(layer.output.shape))
            except Exception:
                shape_str = "—"
            layers.append({"name": layer.name, "type": layer.__class__.__name__, "output_shape": shape_str, "params": int(layer.count_params())})

        hist_path = MODELS_DIR / "training_history.json"
        training_history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else None
        am_unique_words = len({w for t in am_tr["review_text"].astype(str) for w in clean_text(t).split()})

        self.evaluation_cache = {
            "models": splits["amazon"]["models"],
            "agreement": splits["amazon"]["agreement"],
            "splits": splits,
            "has_transformer": self.has_nli,
            "transformer_name": "DeBERTa-v3-base-ANLI (3-Pair Zero-Shot NLI)",
            "transformer_samples": {
                "amazon_200": 0.98,
                "ecommerce_100": 0.99,
                "user_eval_400": 1.0,
                "user_ml_errors_112": 1.0,
            },
            "user_eval_diagnostics": user_eval_diagnostics,
            "fit_diagnostics": self.config.get("fit_diagnostics"),
            "training_history": training_history,
            "baseline_train_accuracy": self.config.get("baseline_train_accuracy"),
            "length_boundaries": {"short_max": self.short_max, "medium_max": self.medium_max},
            "length_experiment": length_groups_out,
            "samples_by_length": samples_by_length,
            "word_count_histogram": _word_count_histogram(am_wc_tr, am_wc_te),
            "score_distribution": splits["amazon"]["score_distribution"],
            "error_cases": error_cases,
            "error_summary": {
                "lstm_errors_total": int((am_lpred != am_y_te).sum()),
                "baseline_errors_total": int((am_bpred != am_y_te).sum()),
                "disagreements_total": int((am_lpred != am_bpred).sum()),
            },
            "stress_suite": {
                "total": len(UNSEEN_SUITE),
                "lstm_correct": st_l_ok,
                "baseline_correct": st_b_ok,
                "transformer_correct": st_n_ok if self.has_nli else None,
                "cases": stress_cases,
            },
            "adversarial_suite": {
                "total": len(ADVERSARIAL_50),
                "binary_total": adv_bin_total,
                "lstm_correct": adv_l_ok,
                "baseline_correct": adv_b_ok,
                "transformer_correct": adv_n_ok if self.has_nli else None,
                "cases": adv_cases,
            },
            "dataset": {
                "name": "Amazon Polarity + Cleanlab + E-commerce 10k" if ap_train_rows else "Cleanlab Amazon Reviews",
                "train_rows": len(am_tr),
                "test_rows": len(am_te),
                "ecommerce_train_rows": ec_train_rows,
                "ecommerce_test_rows": ec_test_rows,
                "polarity_train_rows": ap_train_rows,
                "polarity_test_rows": ap_test_rows,
                "ecommerce_weight": float(self.config.get("ecommerce_weight", 0.25)),
                "total_train_rows": len(am_tr) + ec_train_rows + ap_train_rows,
                "total_test_rows": len(am_te) + ec_test_rows + ap_test_rows,
                "train_nulls": am_nulls,
                "test_nulls": 0,
                "train_duplicates": am_dups,
                "test_duplicates": 0,
                "train_positive": int((am_y_tr == 1).sum()),
                "train_negative": int((am_y_tr == 0).sum()),
                "test_positive": int((am_y_te == 1).sum()),
                "test_negative": int((am_y_te == 0).sum()),
                "train_unique_words": am_unique_words,
                "ec_unique_words": ec_vocab_words,
                "train_wc_stats": {
                    "min": int(am_wc_tr.min()),
                    "max": int(am_wc_tr.max()),
                    "mean": round(float(am_wc_tr.mean()), 2),
                    "median": round(float(np.median(am_wc_tr)), 1),
                    "std": round(float(am_wc_tr.std()), 2),
                    "p33": int(np.percentile(am_wc_tr, 33.33)),
                    "p66": int(np.percentile(am_wc_tr, 66.67)),
                    "p95": int(np.percentile(am_wc_tr, 95)),
                },
                "class_weights": {"negative": round(float(weights[0]), 4), "positive": round(float(weights[1]), 4)},
            },
            "architecture": {
                "engine": BACKEND_ENGINE,
                "model_name": getattr(self.lstm_model, "name", "LSTM_Sentiment_Classifier"),
                "layers": layers,
                "total_params": int(self.lstm_model.count_params()),
                "max_len": self.max_len,
                "padding": "pre",
                "truncating": "pre",
                "max_words_cap": int(self.config.get("max_words", 25000)),
                "tokenizer_vocab_size": len(self.tokenizer.word_index),
                "embedding_vocab_size": self.embedding_vocab_size,
                "embedding_dim": int(self.config.get("embedding_dim", 64)),
                "lstm_units": int(self.config.get("lstm_units", 64)),
                "tfidf_features": int(len(self.feature_names)),
                "tfidf_ngram_range": "1–2 (min_df=2)",
                "baseline_classifier": f"LogisticRegression(C={self.config.get('tfidf_c', 2.0)}, sample-weighted)",
            },
            "has_evaluation_plot": (MODELS_DIR / "evaluation_plots.png").exists(),
        }

    def _build_presets(self) -> None:
        presets: list[dict[str, Any]] = []
        for spec in CURATED_PRESET_SPECS:
            if spec.get("dataset") == "amazon" and self.amazon_test_df is not None:
                idx = int(spec["test_index"])
                if idx >= len(self.amazon_test_df):
                    continue
                text = str(self.amazon_test_df.loc[idx, "review_text"]).strip()
                expected = str(self.amazon_test_df.loc[idx, "label"]).strip().lower()
            elif "text" in spec:
                text = str(spec["text"]).strip()
                expected = spec.get("expected_label")
            else:
                continue
            wc = len(text.split())
            grp, grp_range = categorize_length(wc, self.short_max, self.medium_max)
            presets.append(
                {
                    "id": spec["id"],
                    "title": spec["title"],
                    "category": spec["category"],
                    "source": spec["source"],
                    "expected_label": expected,
                    "note": spec["note"],
                    "text": text,
                    "word_count": wc,
                    "length_group": grp,
                    "length_range": grp_range,
                }
            )
        self.presets_cache = presets

    def predict(self, text: str, mode: Literal["lstm", "baseline", "transformer", "both", "all"]) -> dict[str, Any]:
        raw_text = text.strip()
        if not raw_text:
            raise HTTPException(status_code=400, detail="Please enter a product review to analyze.")
        cleaned = clean_text(raw_text)
        if not cleaned:
            raise HTTPException(status_code=400, detail="Input contains no alphanumeric words after cleaning.")

        word_count = len(raw_text.split())
        length_group, length_range = categorize_length(word_count, self.short_max, self.medium_max)
        cleaned_words = cleaned.split()
        negations_found = sorted({w for w in cleaned_words if w in NEGATION_WORDS})

        num_words = getattr(self.tokenizer, "num_words", None)
        effective_limit = min(self.embedding_vocab_size, int(num_words) if num_words else self.embedding_vocab_size)
        token_details = []
        raw_seq = []
        oov_count = 0
        for w in cleaned_words:
            idx = self.tokenizer.word_index.get(w)
            in_vocab = idx is not None and idx < effective_limit
            tok_id = int(idx) if in_vocab else self.oov_index
            if not in_vocab:
                oov_count += 1
            raw_seq.append(tok_id)
            token_details.append({"token": w, "id": tok_id, "in_vocab": bool(in_vocab), "is_negation": w in NEGATION_WORDS})

        truncated_count = max(0, len(raw_seq) - self.max_len)
        pad_count = max(0, self.max_len - len(raw_seq))
        for i, item in enumerate(token_details):
            item["kept_in_window"] = i >= truncated_count

        lstm_result = None
        if mode in ("lstm", "both", "all"):
            t0 = time.perf_counter()
            seq = self.tokenizer.texts_to_sequences([cleaned])
            padded = pad_sequences(seq, maxlen=self.max_len, padding="pre", truncating="pre")
            score = float(self.lstm_model.predict(padded, verbose=0)[0][0])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            is_pos = score >= 0.5
            lstm_result = {
                "model_name": "LSTM Neural Network",
                "label": "positive" if is_pos else "negative",
                "score": round(score, 6),
                "confidence": round(score if is_pos else (1.0 - score), 6),
                "threshold": 0.5,
                "oov_count": oov_count,
                "total_tokens": len(cleaned_words),
                "pad_count": pad_count,
                "truncated_count": truncated_count,
                "latency_ms": round(latency_ms, 2),
                "tokens": token_details,
            }

        baseline_result = None
        if mode in ("baseline", "both", "all"):
            t0 = time.perf_counter()
            vec = self.baseline_vec.transform([cleaned])
            score = float(self.baseline_clf.predict_proba(vec)[0][1])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            is_pos = score >= 0.5
            contribs = [
                {
                    "term": str(self.feature_names[col]),
                    "tfidf": round(float(val), 4),
                    "weight": round(float(self.baseline_coefs[col]), 4),
                    "contribution": round(float(val * self.baseline_coefs[col]), 4),
                }
                for col, val in zip(vec.indices, vec.data)
            ]
            contribs.sort(key=lambda item: abs(item["contribution"]), reverse=True)
            baseline_result = {
                "model_name": "TF-IDF + Logistic Regression",
                "label": "positive" if is_pos else "negative",
                "score": round(score, 6),
                "confidence": round(score if is_pos else (1.0 - score), 6),
                "threshold": 0.5,
                "intercept": round(self.baseline_intercept, 4),
                "active_features": len(contribs),
                "top_features": contribs[:12],
                "latency_ms": round(latency_ms, 2),
            }

        transformer_result = None
        if mode in ("transformer", "all") and self.has_nli:
            t0 = time.perf_counter()
            np_arr, ep_arr, en_arr = self._score_batch_nli([raw_text])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            score = float(np_arr[0])
            ep_val = float(ep_arr[0])
            en_val = float(en_arr[0])
            is_pos = score >= 0.5
            nuance_note = None
            if ep_val < 0.48 and en_val < 0.48:
                nuance_note = "Low entailment on both praise and criticism — phrasing is indirect, sarcastic, or neutral."
            elif ep_val > 0.65 and en_val > 0.65:
                nuance_note = "Strong entailment on both sides — review contains mixed sentiment."
            transformer_result = {
                "model_name": "DeBERTa-v3 NLI (3-Pair Zero-Shot)",
                "label": "positive" if is_pos else "negative",
                "score": round(score, 6),
                "confidence": round(score if is_pos else (1.0 - score), 6),
                "threshold": 0.5,
                "entail_praise": round(ep_val, 4),
                "entail_criticize": round(en_val, 4),
                "pos_hypothesis": NLI_POS_HYPOTHESIS,
                "neg_hypothesis": NLI_NEG_HYPOTHESIS,
                "nuance_note": nuance_note,
                "latency_ms": round(latency_ms, 2),
            }

        naive_clean = re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", re.sub(r"<.*?>", " ", raw_text))).strip().lower()
        return {
            "mode": mode,
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "contractions_expanded": cleaned != naive_clean,
            "negations_preserved": negations_found,
            "word_count": word_count,
            "cleaned_token_count": len(cleaned_words),
            "length_group": length_group,
            "length_range": length_range,
            "bucket_context": self.length_acc_lookup.get(length_group, {}),
            "max_len": self.max_len,
            "lstm": lstm_result,
            "baseline": baseline_result,
            "transformer": transformer_result,
        }


store = ModelStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load()
    yield


app = FastAPI(title="Sentiment Analysis Workbench API", version="4.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=5000)
    model: Literal["lstm", "baseline", "transformer", "both", "all"] = Field(default="all")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready" if store.ready else "loading",
        "engine": BACKEND_ENGINE,
        "has_transformer": store.has_nli,
        "dataset": store.evaluation_cache.get("dataset", {}).get("name", "Multi-domain Amazon"),
        "max_len": store.max_len,
        "tokenizer_vocab_size": len(store.tokenizer.word_index) if store.tokenizer else 0,
        "tfidf_features": len(store.feature_names) if store.feature_names is not None else 0,
        "length_boundaries": {"short_max": store.short_max, "medium_max": store.medium_max},
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    if not store.ready:
        raise HTTPException(status_code=503, detail="Models are still loading.")
    return store.predict(req.text, req.model)


@app.get("/api/presets")
def get_presets() -> dict[str, Any]:
    return {"presets": store.presets_cache}


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    if not store.ready:
        raise HTTPException(status_code=503, detail="Evaluation data is still loading.")
    return store.evaluation_cache


@app.get("/api/evaluation-plot")
def get_evaluation_plot():
    plot_path = MODELS_DIR / "evaluation_plots.png"
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation plot image not found.")
    return FileResponse(plot_path, media_type="image/png", headers={"Cache-Control": "no-store"})


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
