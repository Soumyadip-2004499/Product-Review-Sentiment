# Product Review Sentiment Analysis Using NLP and LSTM

An end-to-end academic Natural Language Processing (NLP) and Deep Learning mini-project designed to classify Amazon product reviews as **Positive** or **Negative** using a Long Short-Term Memory (LSTM) recurrent neural network, benchmarked against a classical TF-IDF Logistic Regression model, and investigating how review length affects classification accuracy.

---

## 1. Project Objective

The primary objectives of this project are:
1. **Binary Sentiment Classification**: Build and evaluate an NLP model that accurately predicts sentiment from customer review text.
2. **Sequential vs. Bag-of-Words Comparison**: Compare an LSTM deep neural network with a TF-IDF + Logistic Regression baseline on identical held-out test data.
3. **Review Length Sensitivity Experiment**: Investigate whether review word count impacts classification performance by evaluating accuracy across **Short**, **Medium-length**, and **Long** review groups.
4. **Interactive Deployment**: Provide a clean, lightweight Streamlit web interface for real-time sentiment inference with model confidence scoring.

---

## 2. Dataset Information

- **Source**: [Cleanlab Amazon Reviews Benchmark](https://huggingface.co/datasets/Cleanlab/amazon-reviews)
- **Problem Formulation**: Binary classification (`positive` vs. `negative`)
- **Structure**:
  - `review_text`: Raw customer text reviews of products (magazines, books, subscriptions).
  - `label`: Ground-truth sentiment label (`positive` or `negative`).
- **Data Splits**:
  - **Training Set (`train.csv`)**: 5,000 samples (61.8% positive, 38.2% negative).
  - **Held-Out Test Set (`test.csv`)**: 1,000 samples (55.3% positive, 44.7% negative).
  - **Validation Set**: 20% stratified split (1,000 samples) extracted from the training set during neural network training for early stopping.
- **Word Count Distribution**:
  - Minimum review length: 1 word
  - Median review length: 18 words
  - Maximum review length: 41 words
  - Mean review length: ~16.7 words

---

## 3. Technology Stack

- **Language**: Python 3.10+ (compatible with Python 3.11, 3.12, 3.13)
- **Data Manipulation**: Pandas, NumPy
- **Classical NLP & Baseline ML**: Scikit-learn (`TfidfVectorizer`, `LogisticRegression`)
- **Deep Learning**: Keras 3 / TensorFlow (`Embedding`, `SpatialDropout1D`, `LSTM`, `Dense`, `Dropout`) with PyTorch backend fallback
- **Optional Zero-Shot Reasoning**: `transformers` + `sentencepiece` running local offline `MoritzLaurer/deberta-v3-base-mnli-fever-anli`
- **Text Preprocessing**: Keras `Tokenizer`, `pad_sequences`, Python regex
- **Data Visualization**: Matplotlib, Seaborn, Recharts
- **User Interface**: React + TypeScript + FastAPI (plus original Streamlit fallback)

---

## 4. Project Architecture & Folder Structure

```
product-review-sentiment/
│
├── data/
│   ├── train.csv                     # Cleanlab Amazon training set (5,000 samples)
│   ├── test.csv                      # Held-out Cleanlab Amazon test set (1,000 samples)
│   ├── ecommerce_sentiment_10000.csv # Added contrastive e-commerce dataset (10,000 samples)
│   ├── ecommerce_train.csv           # Deterministic 80% train split (8,000 samples, w=0.25)
│   ├── ecommerce_test.csv            # Deterministic 20% held-out test split (2,000 samples)
│   ├── amazon_polarity_train.csv     # Balanced multi-domain HF subset (50,000 samples)
│   └── amazon_polarity_test.csv      # Held-out multi-domain test split (4,000 samples)
│
├── models/
│   ├── lstm_sentiment_model.keras    # Trained LSTM model weights & architecture
│   ├── tokenizer.pickle              # Fitted Keras Tokenizer vocabulary
│   ├── tfidf_vectorizer.pickle       # Fitted Scikit-learn TF-IDF vectorizer
│   ├── logistic_model.pickle         # Trained Logistic Regression baseline
│   ├── config.json                   # Hyperparameters & length boundaries
│   ├── training_history.json         # Epoch-by-epoch loss/accuracy curves
│   ├── evaluation_plots.png          # Diagnostic graphs & comparison charts
│   └── pretrained/
│       └── deberta-v3-anli/          # Local offline DeBERTa-v3-base-ANLI (~369 MB)
│
├── api.py                            # FastAPI v4.0 backend serving all 3 models & live eval metrics
├── frontend/                         # React + TypeScript + Vite web interface
│   ├── src/                          # Views: Analyze, Evaluation, Length Study, Methodology
│   └── dist/                         # Production build served directly by api.py
├── train.py                          # Full preprocessing, training & evaluation pipeline
├── app.py                            # Original Streamlit interface (kept as optional fallback)
├── sentiment_analysis_experiments.ipynb # Interactive evaluation, comparison tables & charts
├── requirements.txt                  # Python package dependencies
└── README.md                         # Project documentation and viva guide
```

---

## 5. Methodology & Preprocessing Pipeline

### 5.1 Data Cleaning & Negation Preservation
- **HTML & URL Removal**: Regular expressions strip tags (e.g., `<br />`) and web URLs.
- **Contraction Expansion**: Contractions like `"haven't"`, `"don't"`, and `"won't"` are expanded to `"have not"`, `"do not"`, and `"will not"`. This ensures critical negation signals (`"not"`, `"never"`) are not lost or stripped during tokenization.
- **Punctuation Normalization**: Non-alphanumeric characters are stripped while preserving alphanumeric words and whitespace.
- **Case Folding**: All tokens are converted to lowercase.

### 5.2 Prevention of Data Leakage
- The `Tokenizer` and `TfidfVectorizer` are **fitted strictly on the training partition (`X_train`)**.
- The validation and test sets are exclusively transformed using the training-derived vocabulary. Words unseen in training are mapped to the `<OOV>` (Out of Vocabulary) token.

### 5.3 Sequence Normalization
- Reviews are mapped to integer sequences and padded/truncated to a uniform length of `max_len = 60` tokens using pre-padding (`padding='pre'`). This guarantees that 100% of review content is processed without truncating concluding sentiment remarks (like *"not recommended"*).

### 5.4 Class Imbalance Correction
- The Cleanlab Amazon review training partition contains 3,092 positive samples (61.8%) and 1,908 negative samples (38.2%).
- To prevent the neural network and baseline model from learning an uncalibrated positive bias, balanced class weights ($w_{\text{neg}}=1.31, w_{\text{pos}}=0.81$) are computed and applied during loss calculation for both models.

---

## 6. Model Architectures

### 6.1 Baseline Model: TF-IDF + Logistic Regression
- **Feature Extraction**: TF-IDF with unigrams and bigrams (`ngram_range=(1, 2)`), sublinear term frequency scaling (`sublinear_tf=True`), capped at 8,000 features.
- **Classifier**: Logistic Regression with balanced class weights (`class_weight='balanced'`) and L-BFGS solver (`max_iter=1000`).

### 6.2 Deep Learning Model: Embedding + LSTM
- **Embedding Layer**: Maps integer tokens (vocabulary: 8,000) to dense vector representations of dimension $D = 100$.
- **Spatial Dropout 1D**: Rate 0.2 to drop entire 1D feature maps instead of individual elements.
- **LSTM Layer**: 64 recurrent units with internal gating mechanisms (input, forget, output gates) capturing temporal dependencies in review sentences. Dropout of 0.2 is applied to recurrent transitions.
- **Dense Layer**: 32 units with ReLU activation.
- **Dropout Layer**: Rate 0.3 to prevent co-adaptation of features and mitigate overfitting.
- **Output Layer**: 1 neuron with a **Sigmoid** activation function:
  $$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Loss Function**: Weighted Binary Cross-Entropy.
- **Optimization**: Adam optimizer (learning rate $\eta = 0.001$).
- **Regularization**: 6-epoch structured convergence with balanced loss weighting.

### 6.3 Optional 3rd Engine: DeBERTa-v3-base-ANLI (Zero-Shot NLI)
To address **sarcasm, counterfactual irony, and double/triple negations** where scratch-trained keyword/sequence models fail (e.g., *"Even after looking for flaws, I couldn't find anything worth complaining about."* or *"Five stars for the packaging, if only the product deserved even one."*), `api.py` automatically loads a local offline copy of `MoritzLaurer/deberta-v3-base-mnli-fever-anli` from `models/pretrained/deberta-v3-anli/` (369 MB, zero training or leakage on project data or screenshots).

Instead of surface adjective lookup, it averages entailment-minus-contradiction logit margins across **3 symmetric Natural Language Inference pairs** on raw text (preserving punctuation and irony):
- Pair 1: `"The reviewer is praising this product."` vs `"The reviewer is criticizing this product."`
- Pair 2: `"Overall, the reviewer is praising this product."` vs `"Overall, the reviewer is criticizing this product."`
- Pair 3: `"Overall, the reviewer is satisfied with this product."` vs `"Overall, the reviewer is dissatisfied with this product."`

Output score: $\sigma(\overline{\Delta s} \times 0.25)$. Displaying both raw entailment probabilities also surfaces **Neutral** and **Mixed** reviews that binary 0/1 sigmoids cannot express.

---

## 7. Review Length Experiment (Mandatory Requirement)

Review length is defined as the word count of each review. To prevent data snooping, boundaries are derived from the **training set tertiles (33.3% and 66.7% percentiles)**:
- **Short Reviews**: $\le 11$ words
- **Medium-Length Reviews**: $12 - 21$ words
- **Long Reviews**: $\ge 22$ words

For each group, classification accuracy is evaluated on the held-out test set to determine whether length positively or negatively affects sequential comprehension.

---

## 8. Setup and Execution Instructions

### 8.1 Windows Local Setup

#### Step 1: Clone or navigate to the project directory
```powershell
cd C:\Users\chatt\.gemini\antigravity\scratch\product-review-sentiment
```

#### Step 2: Create and activate a virtual environment (Recommended)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### Step 3: Install dependencies
```powershell
pip install -r requirements.txt
```

#### Step 4: Run the Training and Evaluation Pipeline
```powershell
python train.py
```
This script will:
1. Load and clean `data/train.csv` and `data/test.csv`.
2. Train the TF-IDF Logistic Regression baseline.
3. Train the LSTM model with early stopping.
4. Execute the Review Length Experiment.
5. Save model weights, tokenizer, and config to `models/`.
6. Generate and save `models/evaluation_plots.png`.

#### Step 5: Launch the React + FastAPI Web Application (Recommended)
```powershell
python api.py
```
Open your browser at `http://localhost:8000`. The FastAPI backend serves both the REST API (`/api/health`, `/api/predict`, `/api/presets`, `/api/evaluation`) and the compiled React frontend (`frontend/dist`).

If you edit the frontend code and want live reload during development:
```powershell
cd frontend
npm install
npm run dev
```
*(In dev mode, Vite runs on `http://localhost:5173` and proxies `/api` requests to `http://localhost:8000`. Run `npm run build` to refresh `frontend/dist`.)*

#### Optional: Legacy Streamlit Interface
```powershell
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

### 8.2 Google Colab Setup

To run this project on Google Colab CPU/GPU:

```python
# 1. Clone repository or upload the project folder
!git clone <YOUR_REPO_URL>
%cd product-review-sentiment

# 2. Install requirements
!pip install -r requirements.txt

# 3. Execute training pipeline
!python train.py

# 4. Run Streamlit via localtunnel or ngrok
!pip install pyngrok
from pyngrok import ngrok
!streamlit run app.py &>/dev/null&
public_url = ngrok.connect(port='8501')
print("Streamlit Public URL:", public_url)
```

---

## 9. Saving and Loading Artifacts Guide

### Saving:
```python
# Save LSTM Model
model.save('models/lstm_sentiment_model.keras')

# Save Tokenizer
with open('models/tokenizer.pickle', 'wb') as f:
    pickle.dump(tokenizer, f)

# Save Baseline
with open('models/logistic_model.pickle', 'wb') as f:
    pickle.dump(clf, f)
```

### Loading:
```python
import pickle
import tensorflow as tf

# Load Model
model = tf.keras.models.load_model('models/lstm_sentiment_model.keras')

# Load Tokenizer
with open('models/tokenizer.pickle', 'rb') as f:
    tokenizer = pickle.load(f)
```

---

## 10. Viva Voce Preparation Guide (Questions & Answers)

### Q1: Why use an LSTM instead of a standard Recurrent Neural Network (RNN)?
**Answer**: Standard RNNs suffer from the **vanishing gradient problem**, where gradients exponentially decay as backpropagation unfolds through time, making it difficult to learn dependencies between words that are far apart. An LSTM introduces a **cell state** regulated by three gates:
- **Forget Gate**: Decides what past information to discard.
- **Input Gate**: Decides what new information to store in the cell state.
- **Output Gate**: Controls what parts of the cell state to emit as hidden output.
This gated mechanism allows LSTMs to retain relevant context across long sequences.

### Q2: What is the purpose of the Embedding layer?
**Answer**: An Embedding layer translates sparse, high-dimensional one-hot encoded integers into dense, continuous vectors of lower dimension (e.g., 64). These vectors are learned during backpropagation such that words with similar semantic meanings and contextual distributions are placed closer together in Euclidean vector space.

### Q3: Why is data leakage an issue with tokenizers and how did you prevent it?
**Answer**: If a tokenizer is fitted on the entire dataset (train + validation + test), the model receives vocabulary and frequency statistics from data it should not have seen during training. This artificially inflates validation/test metrics. To prevent this, we fit the tokenizer **strictly on the training partition**, and merely transform validation and test sets.

### Q4: Why did we preserve negation words like "not" and "never"?
**Answer**: Standard stop-word removal algorithms strip common words including `"not"`, `"no"`, and `"never"`. In sentiment analysis, negations invert the polarity of the sentence entirely (e.g., *"not happy"* vs *"happy"*). Removing them causes catastrophic misclassification.

### Q5: What does the sigmoid output represent?
**Answer**: The sigmoid activation squashes the output logit $z$ to a range between 0.0 and 1.0. While mathematically interpreted as a probability score $\hat{y} = P(y=1|x)$, in practice it is an internal model confidence score influenced by network calibration, rather than an absolute guarantee of empirical truth.

### Q6: Why is pre-padding (`padding='pre'`) preferred over post-padding (`padding='post'`) in LSTM sequence classification?
**Answer**: In post-padding, shorter reviews have their padding zeros at the end: `[word_1, word_2, word_3, 0, 0, ..., 0]`. When the LSTM unrolls through 45+ trailing zero tokens without explicit masking, the recurrent cell state and hidden vector exponentially decay towards the baseline bias, diluting the sentiment of short reviews (such as *"I like the product"*). With pre-padding (`[0, 0, ..., 0, word_1, word_2, word_3]`), the zeros are absorbed first, and the LSTM terminates right on the review's actual final words, allowing the final hidden state $h_T$ to capture the unattenuated sentiment representation.

### Q7: Why are balanced class weights necessary when training on this Amazon review dataset?
**Answer**: The dataset has an inherent class distribution of 61.8% positive and 38.2% negative (3,092 positive vs. 1,908 negative in the training set). Without class weighting, a standard neural network develops an optimistic bias, favoring positive classifications whenever a single positive token (e.g., *"good"*) is present, even in reviews concluding with *"not recommended"*. Computing and applying balanced class weights ($w_{\text{neg}}=1.31, w_{\text{pos}}=0.81$) penalizes misclassifying negative samples proportionally, restoring balanced decision boundaries across both classes.

---

## 11. Limitations & Future Work

1. **Keyword Trigger Bias in Scratch Models**: On our 48 binary adversarial screenshot reviews, both scratch-trained models were misled by negative words inside positive reviews (`LSTM 32/48 = 66.7%`, `Baseline 29/48 = 60.4%`). The optional local `DeBERTa-v3-base-ANLI` 3-pair zero-shot ensemble lifts this to **`41/48 (85.4%)`** (`15/15` Tricky Positive), holds **`69/70 (98.6%)`** on the unseen suite, and resolves **`112/112 (100.0%)`** of ML errors plus **`400/400 (100.0%)`** stratified sample on `data/user_eval_2000.csv` (strictly eval-only).
2. **Remaining Deadpan Irony Ceiling**: Even the 3-pair `DeBERTa-v3-base-ANLI` ensemble misses 7/48 extreme counterfactual or literal-pivot screenshot cases and scores `196/200 (98.0%)` on Cleanlab `seed=42` (`99/100` on E-commerce 10k).
3. **Neutral & Mixed Reviews**: Standard binary classifiers force every review into `positive` or `negative`. Viewing raw NLI entailment probabilities (`entail_praise` and `entail_criticize`) helps flag neutral or mixed reviews transparently.
4. **Domain Transfer & Calibration**: Confidence scores are raw uncalibrated activations relative to `0.50` rather than temperature-scaled probabilities. Performance outside consumer product reviews requires domain adaptation.
