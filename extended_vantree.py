import os
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import emoji
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Embedding, Dense, Dropout, Bidirectional, LSTM,
    GlobalMaxPooling1D, Multiply, Concatenate, LayerNormalization,
    MultiHeadAttention, Add
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, jaccard_score
)

EMOTION_COLS = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "love", "optimism", "pessimism",
    "sadness", "surprise", "trust"
]
N_EMOTIONS = len(EMOTION_COLS)

STANCE_LABELS = {
    4: "Fully Favor",
    3: "Partially Favor",
    2: "Neutral",
    1: "Partially Against",
    0: "Fully Against"
}
N_STANCE = 5

SENTIMENT_LABELS = {
    4: "Fully Positive",
    3: "Partially Positive",
    2: "Neither",
    1: "Partially Negative",
    0: "Fully Negative"
}
N_SENTIMENT = 5

SARCASM_LABELS = {0: "Not Sarcastic", 1: "Sarcastic"}

EMOJI_EMOTION_LABELS = [
    "joy", "sadness", "anger", "fear",
    "disgust", "surprise", "sarcasm", "neutral"
]
EMOJI_EMO_IDX = {e: i for i, e in enumerate(EMOJI_EMOTION_LABELS)}

EMOJI_MAP = {}


def load_emoji_map_from_excel(path: str):
    df = pd.read_excel(path)
    df.columns = [c.strip().lower() for c in df.columns]

    col_emoji   = next((c for c in df.columns if "emoji" in c), None)
    col_cat     = next((c for c in df.columns if "category" in c or "emotion" in c), None)
    col_sarcasm = next((c for c in df.columns if "sarcasm" in c), None)

    if col_emoji is None:
        print(f"  WARNING: 'emoji' column not found in {path}. Columns: {list(df.columns)}")
        return

    loaded = 0
    for _, row in df.iterrows():
        em = str(row[col_emoji]).strip()
        if not em or em == "nan":
            continue
        cat = str(row[col_cat]).strip().lower() if col_cat else "neutral"
        if cat not in EMOJI_EMO_IDX:
            cat = "neutral"
        try:
            sar = float(row[col_sarcasm]) if col_sarcasm else 0.0
        except (ValueError, TypeError):
            sar = 0.0
        sar = max(0.0, min(1.0, sar))
        EMOJI_MAP[em] = (cat, sar)
        loaded += 1

    print(f"  Loaded {loaded} emojis from {path}")


def extract_emoji_features(text: str):
    vec    = np.zeros(len(EMOJI_EMOTION_LABELS), dtype=np.float32)
    scores = []
    found  = 0
    extracted = [item["emoji"] for item in emoji.emoji_list(str(text))]
    for em in extracted:
        clean_em = em.replace("\ufe0f", "")
        match = EMOJI_MAP.get(em) or EMOJI_MAP.get(clean_em)
        if match:
            emo_label, sar = match
            idx = EMOJI_EMO_IDX.get(emo_label, EMOJI_EMO_IDX["neutral"])
            vec[idx] += 1.0
            scores.append(sar)
            found += 1
    if found > 0:
        vec           = vec / found
        sarcasm_score = float(np.mean(scores))
    else:
        vec[EMOJI_EMO_IDX["neutral"]] = 1.0
        sarcasm_score = 0.0
    return vec, sarcasm_score


def extract_emoji_features_batch(texts):
    evecs, sscores = [], []
    for t in texts:
        ev, ss = extract_emoji_features(str(t))
        evecs.append(ev)
        sscores.append([ss])
    return (np.array(evecs,   dtype=np.float32),
            np.array(sscores, dtype=np.float32))


vader_analyzer = SentimentIntensityAnalyzer()


def preprocess_tweet(text: str) -> str:
    text = str(text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z\s_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _polarity(text: str) -> float:
    tb = TextBlob(text).sentiment.polarity
    vd = vader_analyzer.polarity_scores(text)["compound"]
    return (tb + vd) / 2.0


def get_stance_label(text: str) -> int:
    avg = _polarity(text)
    if avg > 0.5:    return 4
    elif avg > 0.0:  return 3
    elif avg == 0.0: return 2
    elif avg > -0.5: return 1
    else:            return 0


def get_sentiment_label(text: str) -> int:
    avg = _polarity(text)
    if avg > 0.5:    return 4
    elif avg > 0.0:  return 3
    elif avg == 0.0: return 2
    elif avg > -0.5: return 1
    else:            return 0


_sarcasm_detector_cache = None


def _get_sarcasm_detector():
    global _sarcasm_detector_cache
    if _sarcasm_detector_cache is None:
        try:
            from transformers import pipeline as hf_pipeline
            print("  Loading irony BERT model (once)...")
            _sarcasm_detector_cache = hf_pipeline(
                "text-classification",
                model="cardiffnlp/twitter-roberta-base-irony",
                truncation=True,
                max_length=512,
            )
            print("  Irony model loaded")
        except Exception as e:
            print(f"  Irony model unavailable ({e}) — polarity fallback only")
            _sarcasm_detector_cache = None
    return _sarcasm_detector_cache


def get_sarcasm_label(text: str, sarcasm_score: float) -> int:
    if sarcasm_score >= 0.5:
        return 1
    avg = _polarity(text)
    if avg > 0.2 and sarcasm_score >= 0.3:
        return 1
    detector = _get_sarcasm_detector()
    if detector is not None:
        try:
            result = detector(text[:512])[0]
            if result["label"] == "irony" and result["score"] > 0.7:
                return 1
        except Exception:
            pass
    return 0


def load_semeval_file(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep="\t", quoting=3, encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    if "Tweet" in df.columns:
        df.rename(columns={"Tweet": "tweet"}, inplace=True)
    print(f"  Loaded : {os.path.basename(filepath)}  |  Shape: {df.shape}")
    return df


def prepare_features(df: pd.DataFrame, label: str = "TRAIN") -> pd.DataFrame:
    print(f"  Preparing features for {label} set ...")
    tweets = df["tweet"].tolist()
    emoji_vecs, sarcasm_scores_arr = extract_emoji_features_batch(tweets)
    clean_tweets, stances, sentiments, sarcasms = [], [], [], []
    for i, tweet in enumerate(tweets):
        t = str(tweet)
        clean_tweets.append(preprocess_tweet(t))
        stances.append(get_stance_label(t))
        sentiments.append(get_sentiment_label(t))
        sarcasms.append(get_sarcasm_label(t, float(sarcasm_scores_arr[i])))
    df = df.copy()
    df["clean_tweet"]   = clean_tweets
    df["stance"]        = stances
    df["sentiment"]     = sentiments
    df["sarcasm"]       = sarcasms
    df["emoji_vec"]     = list(emoji_vecs)
    df["emoji_sarcasm"] = sarcasm_scores_arr.flatten()
    return df


def build_extended_vantree_mtl(
        vocab_size:       int,
        max_len:          int,
        embedding_matrix: np.ndarray,
        embedding_dim:    int   = 300,
        bilstm_units:     int   = 64,
        num_heads:        int   = 4,
        dropout_rate:     float = 0.2,
) -> Model:

    text_input          = Input(shape=(max_len,), name="text_input")
    emoji_vec_input     = Input(shape=(8,),       name="emoji_vec_input")
    emoji_sarcasm_input = Input(shape=(1,),       name="emoji_sarcasm_input")

    emb = Embedding(
        input_dim    = vocab_size,
        output_dim   = embedding_dim,
        weights      = [embedding_matrix],
        input_length = max_len,
        trainable    = True,
        name         = "glove_embedding"
    )(text_input)

    dense_matrix = Dense(bilstm_units * 2, activation="relu",
                         name="dense_matrix")(emb)

    bilstm1 = Bidirectional(
        LSTM(bilstm_units, return_sequences=True), name="bilstm_branch1"
    )(dense_matrix)
    bilstm2 = Bidirectional(
        LSTM(bilstm_units, return_sequences=True), name="bilstm_branch2"
    )(dense_matrix)

    gate1 = Dense(bilstm_units * 2, activation="sigmoid", name="gate1")(bilstm1)
    gate2 = Dense(bilstm_units * 2, activation="sigmoid", name="gate2")(bilstm2)
    z1    = Multiply(name="gated_z1")([gate1, bilstm1])
    z2    = Multiply(name="gated_z2")([gate2, bilstm2])

    zc = Concatenate(name="dual_bilstm_concat")([z1, z2])
    hg = Dense(bilstm_units * 2, activation="relu", name="Hg")(zc)

    mha = MultiHeadAttention(
        num_heads = num_heads,
        key_dim   = bilstm_units * 2 // num_heads,
        name      = "multi_head_attention"
    )(hg, hg)
    mha = Add(name="residual_add")([mha, hg])
    mha = LayerNormalization(name="layer_norm")(mha)
    mha = Dense(bilstm_units * 2, activation="relu", name="relu_after_mha")(mha)
    mha = Dropout(dropout_rate, name="dropout")(mha)

    shared_rep = GlobalMaxPooling1D(name="global_max_pool")(mha)

    emoji_concat = Concatenate(name="emoji_concat")(
                       [emoji_vec_input, emoji_sarcasm_input])
    emoji_feat   = Dense(32, activation="relu", name="emoji_dense1")(emoji_concat)
    emoji_feat   = Dense(16, activation="relu", name="emoji_dense2")(emoji_feat)

    stance_fc  = Dense(64, activation="relu", name="stance_fc")(shared_rep)
    stance_out = Dense(N_STANCE, activation="softmax", name="stance_out")(stance_fc)

    sentiment_fc  = Dense(64, activation="relu", name="sentiment_fc")(shared_rep)
    sentiment_out = Dense(N_SENTIMENT, activation="softmax",
                          name="sentiment_out")(sentiment_fc)

    emotion_merged = Concatenate(name="emotion_concat")([shared_rep, emoji_feat])
    emotion_fc1    = Dense(256, activation="relu",  name="emotion_fc1")(emotion_merged)
    emotion_fc1    = Dropout(0.2, name="emotion_dropout1")(emotion_fc1)
    emotion_fc2    = Dense(128, activation="relu",  name="emotion_fc2")(emotion_fc1)
    emotion_fc2    = Dropout(0.2, name="emotion_dropout2")(emotion_fc2)
    emotion_fc3    = Dense(64,  activation="relu",  name="emotion_fc3")(emotion_fc2)
    emotion_out    = Dense(N_EMOTIONS, activation="sigmoid",
                           name="emotion_out")(emotion_fc3)

    sarcasm_merged = Concatenate(name="sarcasm_concat")([shared_rep, emoji_feat])
    sarcasm_fc     = Dense(64, activation="relu",   name="sarcasm_fc1")(sarcasm_merged)
    sarcasm_fc     = Dense(32, activation="relu",   name="sarcasm_fc2")(sarcasm_fc)
    sarcasm_out    = Dense(2,  activation="softmax", name="sarcasm_out")(sarcasm_fc)

    model = Model(
        inputs  = [text_input, emoji_vec_input, emoji_sarcasm_input],
        outputs = [stance_out, sentiment_out, emotion_out, sarcasm_out],
        name    = "Extended_VanTreeMTL_4Tasks"
    )
    return model


def focal_binary_crossentropy(gamma: float = 2.0, pos_weight: float = 3.0):
    def loss_fn(y_true, y_pred):
        y_pred   = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce      = -(pos_weight * y_true * tf.math.log(y_pred)
                     + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        p_t      = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        focal_wt = tf.pow(1.0 - p_t, gamma)
        return tf.reduce_mean(focal_wt * bce)
    return loss_fn


LAMBDA1 = 0.30
LAMBDA2 = 0.20
LAMBDA3 = 0.35
LAMBDA4 = 0.15


def compile_model(model: Model, learning_rate: float = 0.001) -> Model:
    model.compile(
        optimizer    = AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss         = {
            "stance_out":    "categorical_crossentropy",
            "sentiment_out": "categorical_crossentropy",
            "emotion_out":   focal_binary_crossentropy(gamma=2.0, pos_weight=3.0),
            "sarcasm_out":   "categorical_crossentropy",
        },
        loss_weights = {
            "stance_out":    LAMBDA1,
            "sentiment_out": LAMBDA2,
            "emotion_out":   LAMBDA3,
            "sarcasm_out":   LAMBDA4,
        },
        metrics = {
            "stance_out":    ["accuracy"],
            "sentiment_out": ["accuracy"],
            "emotion_out":   ["accuracy"],
            "sarcasm_out":   ["accuracy"],
        }
    )
    return model


def load_glove(glove_path: str, word_index: dict,
               embedding_dim: int = 300, max_words: int = 20000) -> np.ndarray:
    print(f"  Loading GloVe from: {glove_path}")
    glove_index = {}
    with open(glove_path, encoding="utf-8") as f:
        for line in f:
            vals = line.split()
            glove_index[vals[0]] = np.array(vals[1:], dtype="float32")
    vocab_size = min(len(word_index) + 1, max_words)
    matrix     = np.zeros((vocab_size, embedding_dim), dtype=np.float32)
    hits = 0
    for word, idx in word_index.items():
        if idx < vocab_size and word in glove_index:
            matrix[idx] = glove_index[word]
            hits += 1
    print(f"  GloVe coverage: {hits}/{vocab_size} tokens")
    return matrix


def find_best_threshold(y_true: np.ndarray, y_pred_prob: np.ndarray) -> float:
    best_f1, best_t = 0.0, 0.35
    for t in np.arange(0.20, 0.61, 0.05):
        y_pred = (y_pred_prob >= t).astype(np.int32)
        f1     = f1_score(y_true.astype(np.int32), y_pred,
                          average="micro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"  Best threshold: {best_t:.2f}  (F1_mic={best_f1*100:.2f}%)")
    return float(best_t)


def evaluate_single_label(y_true_onehot: np.ndarray,
                            y_pred_prob:   np.ndarray,
                            task_name:     str) -> dict:
    y_true = np.argmax(y_true_onehot.astype(np.int32), axis=1)
    y_pred = np.argmax(y_pred_prob,                    axis=1)
    acc  = accuracy_score(y_true, y_pred)
    pmic = precision_score(y_true, y_pred, average="micro", zero_division=0)
    rmic = recall_score(y_true,    y_pred, average="micro", zero_division=0)
    f1m  = f1_score(y_true,        y_pred, average="micro", zero_division=0)
    f1ma = f1_score(y_true,        y_pred, average="macro", zero_division=0)
    print(f"\n  {'─'*57}")
    print(f"  {task_name}")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  P_mic    : {pmic*100:.2f}%")
    print(f"  R_mic    : {rmic*100:.2f}%")
    print(f"  F1_mic   : {f1m*100:.2f}%")
    print(f"  F1_mac   : {f1ma*100:.2f}%")
    return {"accuracy": acc, "P_mic": pmic,
            "R_mic": rmic, "F1_mic": f1m, "F1_mac": f1ma}


def evaluate_multilabel(y_true: np.ndarray,
                         y_pred_prob: np.ndarray,
                         threshold: float = 0.35) -> dict:
    y_pred = (y_pred_prob >= threshold).astype(np.int32)
    y_true = y_true.astype(np.int32)
    print(f"\n  {'─'*57}")
    print(f"  EMOTION DETECTION — 11-label  (threshold={threshold})")
    print(f"  {'─'*57}")
    print(f"  {'Emotion':<16}  P%     R%     F1%")
    print(f"  {'─'*57}")
    per_label = {}
    for i, col in enumerate(EMOTION_COLS):
        p  = precision_score(y_true[:, i], y_pred[:, i], zero_division=0)
        r  = recall_score(y_true[:, i],    y_pred[:, i], zero_division=0)
        f1 = f1_score(y_true[:, i],        y_pred[:, i], zero_division=0)
        sup = int(y_true[:, i].sum())
        per_label[col] = {"precision": p, "recall": r, "f1": f1, "support": sup}
        print(f"  {col:<16}  {p*100:5.1f}  {r*100:5.1f}  {f1*100:5.1f}")
    p_mic   = precision_score(y_true, y_pred, average="micro",    zero_division=0)
    r_mic   = recall_score(y_true,    y_pred, average="micro",    zero_division=0)
    f1_mic  = f1_score(y_true,        y_pred, average="micro",    zero_division=0)
    f1_mac  = f1_score(y_true,        y_pred, average="macro",    zero_division=0)
    jaccard = jaccard_score(y_true,   y_pred, average="samples",  zero_division=0)
    print(f"  {'─'*57}")
    print(f"  P_mic    : {p_mic*100:.2f}%")
    print(f"  R_mic    : {r_mic*100:.2f}%")
    print(f"  F1_mic   : {f1_mic*100:.2f}%")
    print(f"  F1_mac   : {f1_mac*100:.2f}%")
    print(f"  Jaccard  : {jaccard*100:.2f}%   (official SemEval-2018 metric)")
    return {"P_mic": p_mic, "R_mic": r_mic, "F1_mic": f1_mic,
            "F1_mac": f1_mac, "Jaccard": jaccard, "per_label": per_label}


def plot_training_history(history, results: dict,
                           save_path: str = "task_performance_dashboard.png"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Extended VanTreeMTL — 4-Task Performance Dashboard",
                 fontsize=14, fontweight="bold")
    hist = history.history
    ax = axes[0]
    ax.plot(hist.get("loss",     []), label="Train Loss", color="#2196F3", lw=2)
    ax.plot(hist.get("val_loss", []), label="Val Loss",   color="#FF5722",
            lw=2, linestyle="--")
    ax.set_title("Combined Loss  L(θ) = Σλ·Lᵢ")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1]
    task_keys = {
        "Stance":    "stance_out_accuracy",
        "Sentiment": "sentiment_out_accuracy",
        "Emotion":   "emotion_out_accuracy",
        "Sarcasm":   "sarcasm_out_accuracy",
    }
    colors = ["#E91E63", "#9C27B0", "#4CAF50", "#FF9800"]
    for (lbl, key), col in zip(task_keys.items(), colors):
        vals = hist.get(key, [])
        if vals:
            ax.plot(vals, label=lbl, color=col, lw=2)
    ax.set_title("Training Accuracy — All 4 Tasks")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[2]
    task_names  = ["Stance\n(5-class)", "Sentiment\n(5-class)",
                   "Emotion\n(11-label)", "Sarcasm\n(binary)"]
    result_keys = ["stance", "sentiment", "emotion", "sarcasm"]
    f1_values   = [results.get(k, {}).get("F1_mic", 0.0) * 100 for k in result_keys]
    bar_colors  = ["#E91E63", "#9C27B0", "#4CAF50", "#FF9800"]
    bars = ax.bar(task_names, f1_values, color=bar_colors,
                  edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, f1_values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_title("Final F1-Micro Scores (Training Set)")
    ax.set_ylabel("F1-Micro (%)"); ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)
    jaccard = results.get("emotion", {}).get("Jaccard", None)
    if jaccard is not None:
        ax.text(2, f1_values[2] - 10,
                f"Jaccard\n{jaccard*100:.1f}%",
                ha="center", fontsize=8, color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Dashboard saved → {save_path}")


def run_pipeline(
    train_path:    str,
    test_path:     str,
    glove_path:    str   = None,
    max_words:     int   = 20000,
    max_len:       int   = 60,
    embedding_dim: int   = 300,
    epochs:        int   = 17,
    batch_size:    int   = 32,
    threshold:     float = 0.35,
    val_split:     float = 0.10,
    emoji_excel:   str   = "emoji_mapping.xlsx",
):
    print("\n" + "="*60)
    print("  EXTENDED VanTreeMTL — 4 Tasks")
    print("  Stance | Sentiment | Emotion | Sarcasm")
    print("="*60)

    if os.path.exists(emoji_excel):
        print(f"\n  Loading emoji map from {emoji_excel} ...")
        load_emoji_map_from_excel(emoji_excel)
    else:
        print(f"\n  {emoji_excel} not found — EMOJI_MAP is empty.")
        print("  Place emoji_mapping.xlsx in the same folder to enable emoji features.")

    print("\n[1/7] Loading datasets ...")
    df_train = load_semeval_file(train_path)
    df_test  = load_semeval_file(test_path)

    print("\n[2/7] Feature engineering ...")
    df_train = prepare_features(df_train, label="TRAIN")
    df_test  = prepare_features(df_test,  label="TEST")

    print("\n[3/7] Tokenising ...")
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df_train["clean_tweet"].tolist())

    def encode(df):
        seqs = tokenizer.texts_to_sequences(df["clean_tweet"].tolist())
        return pad_sequences(seqs, maxlen=max_len, padding="post")

    X_train_text = encode(df_train)
    X_test_text  = encode(df_test)
    vocab_size   = min(len(tokenizer.word_index) + 1, max_words)
    print(f"  Vocab size   : {vocab_size}")
    print(f"  Train shape  : {X_train_text.shape}")
    print(f"  Test  shape  : {X_test_text.shape}")

    X_train_evec = np.stack(df_train["emoji_vec"].values).astype(np.float32)
    X_train_esar = df_train["emoji_sarcasm"].values.reshape(-1, 1).astype(np.float32)
    X_test_evec  = np.stack(df_test["emoji_vec"].values).astype(np.float32)
    X_test_esar  = df_test["emoji_sarcasm"].values.reshape(-1, 1).astype(np.float32)

    print("\n[4/7] Building targets ...")
    y_train_stance    = tf.keras.utils.to_categorical(
        df_train["stance"].values, num_classes=N_STANCE).astype(np.float32)
    y_train_sentiment = tf.keras.utils.to_categorical(
        df_train["sentiment"].values, num_classes=N_SENTIMENT).astype(np.float32)
    y_train_emotion   = df_train[EMOTION_COLS].values.astype(np.float32)
    y_train_sarcasm   = tf.keras.utils.to_categorical(
        df_train["sarcasm"].values, num_classes=2).astype(np.float32)

    print("\n[5/7] Building embedding matrix ...")
    if glove_path and os.path.exists(glove_path):
        embedding_matrix = load_glove(
            glove_path, tokenizer.word_index, embedding_dim, max_words)
    else:
        print("  GloVe not found — using random initialisation.")
        embedding_matrix = np.random.normal(
            0, 0.05, (vocab_size, embedding_dim)).astype(np.float32)

    print("\n[6/7] Building model ...")
    model = build_extended_vantree_mtl(
        vocab_size       = vocab_size,
        max_len          = max_len,
        embedding_matrix = embedding_matrix,
        embedding_dim    = embedding_dim,
    )
    model = compile_model(model)
    model.summary()
    print(f"\n  Total parameters : {model.count_params():,}")
    print(f"  Loss: λ1={LAMBDA1}  λ2={LAMBDA2}  λ3={LAMBDA3}  λ4={LAMBDA4}")

    print(f"\n[7/7] Training  (epochs={epochs}, batch={batch_size}) ...")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3,
            min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            "best_vantree_mtl.keras",
            monitor="val_loss", save_best_only=True, verbose=0),
    ]

    history = model.fit(
        x = [X_train_text, X_train_evec, X_train_esar],
        y = {
            "stance_out":    y_train_stance,
            "sentiment_out": y_train_sentiment,
            "emotion_out":   y_train_emotion,
            "sarcasm_out":   y_train_sarcasm,
        },
        validation_split = val_split,
        epochs           = epochs,
        batch_size       = batch_size,
        callbacks        = callbacks,
        verbose          = 1,
    )

    print("\n" + "="*60)
    print("  PREDICTING ON TEST SET ...")
    print("="*60)
    preds = model.predict([X_test_text, X_test_evec, X_test_esar], verbose=1)

    print("\n" + "="*60)
    print("  SELF-EVALUATION ON TRAINING DATA")
    print("="*60)
    train_preds = model.predict(
        [X_train_text, X_train_evec, X_train_esar], verbose=0)

    results = {}
    results["stance"]    = evaluate_single_label(
        y_train_stance,    train_preds[0], "STANCE DETECTION (5-class)")
    results["sentiment"] = evaluate_single_label(
        y_train_sentiment, train_preds[1], "SENTIMENT ANALYSIS (5-class)")

    print("\n  Auto-tuning emotion threshold ...")
    best_thresh = find_best_threshold(y_train_emotion, train_preds[2])
    results["emotion"]   = evaluate_multilabel(
        y_train_emotion, train_preds[2], best_thresh)
    results["sarcasm"]   = evaluate_single_label(
        y_train_sarcasm,   train_preds[3], "SARCASM DETECTION (binary)")

    print("\n  Generating Performance Dashboard...")
    plot_training_history(history, results)

    pred_emotion   = preds[2]
    pred_stance    = preds[0]
    pred_sentiment = preds[1]
    pred_sarcasm   = preds[3]
    pred_binary    = (pred_emotion >= best_thresh).astype(int)

    out_df = df_test[["ID", "tweet"]].copy()
    out_df["stance_pred"]    = [STANCE_LABELS[i]
                                 for i in np.argmax(pred_stance, axis=1)]
    out_df["stance_conf"]    = np.max(pred_stance, axis=1).round(4)
    out_df["sentiment_pred"] = [SENTIMENT_LABELS[i]
                                 for i in np.argmax(pred_sentiment, axis=1)]
    out_df["sentiment_conf"] = np.max(pred_sentiment, axis=1).round(4)
    for i, col in enumerate(EMOTION_COLS):
        out_df[col] = pred_binary[:, i]
    for i, col in enumerate(EMOTION_COLS):
        out_df[f"{col}_score"] = pred_emotion[:, i].round(4)
    out_df["sarcasm_pred"]   = ["Sarcastic" if i == 1 else "Not Sarcastic"
                                  for i in np.argmax(pred_sarcasm, axis=1)]
    out_df["sarcasm_conf"]   = np.max(pred_sarcasm, axis=1).round(4)
    out_df.to_csv("test_predictions.csv", index=False)

    artifacts = {
        "df_train":           df_train,
        "y_train_stance":     y_train_stance,
        "y_train_sentiment":  y_train_sentiment,
        "y_train_emotion":    y_train_emotion,
        "y_train_sarcasm":    y_train_sarcasm,
    }

    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    print(f"  Training tweets   : {len(df_train)}")
    print(f"  Test tweets       : {len(df_test)}")
    print(f"  Stance   F1_mic   : {results['stance']['F1_mic']*100:.2f}%")
    print(f"  Sentiment F1_mic  : {results['sentiment']['F1_mic']*100:.2f}%")
    print(f"  Emotion  F1_mic   : {results['emotion']['F1_mic']*100:.2f}%")
    print(f"  Emotion  Jaccard  : {results['emotion']['Jaccard']*100:.2f}%")
    print(f"  Sarcasm  F1_mic   : {results['sarcasm']['F1_mic']*100:.2f}%")
    print(f"  Predictions saved → test_predictions.csv")
    print("="*60)

    return model, tokenizer, history, results, out_df, artifacts


# ==============================================================================
# UPGRADED INFERENCE: MULTI-SIGNAL SARCASM + TRUE INTENT + EMOJI ABLATION
# ==============================================================================

def _strip_emojis(text: str) -> str:
    return emoji.replace_emoji(str(text), replace="").strip()


def _synthesize_true_intent(stance: str, sentiment: str, sarcasm: str, sarcasm_conf: float) -> dict:
    """Cross-task meta-layer: resolves conflicts when sarcasm inverts literal sentiment."""
    is_sarcastic = (sarcasm == "Sarcastic")
    pos_sentiments = {"Fully Positive", "Partially Positive"}
    neg_sentiments = {"Fully Negative", "Partially Negative"}

    if is_sarcastic and sentiment in pos_sentiments:
        return {
            "inverted": True,
            "true_sentiment": "Negative (Sarcastic Inversion)",
            "true_stance": "Against / Critical" if "Favor" in stance else stance,
            "explanation": f"Literal text reads '{sentiment}', but detected sarcasm ({sarcasm_conf*100:.0f}%) flips true underlying intent to Negative."
        }
    elif is_sarcastic and sentiment in neg_sentiments:
        return {
            "inverted": True,
            "true_sentiment": "Ironic / Mock-Negative",
            "true_stance": stance,
            "explanation": f"Sarcasm ({sarcasm_conf*100:.0f}%) detected alongside negative phrasing—likely hyperbolic or ironic commentary."
        }
    return {
        "inverted": False,
        "true_sentiment": sentiment,
        "true_stance": stance,
        "explanation": "Literal sentiment and pragmatic intent are aligned (no sarcastic inversion)."
    }


def _single_forward_pass(tweet: str, model: Model, tokenizer: Tokenizer, max_len: int, threshold: float) -> dict:
    ev, ss = extract_emoji_features(tweet)
    X_ev = ev.reshape(1, -1)
    X_ss = np.array([[ss]], dtype=np.float32)
    X_txt = pad_sequences(
        tokenizer.texts_to_sequences([preprocess_tweet(tweet)]),
        maxlen=max_len, padding="post"
    )
    preds = model.predict([X_txt, X_ev, X_ss], verbose=0)

    stance_probs = preds[0][0].copy()
    sent_probs   = preds[1][0].copy()
    emo_probs    = preds[2][0].copy()
    sarc_probs   = preds[3][0].copy()

    # 1. Multi-Signal Sarcasm Fusion (VanTreeMTL + Dual-Pass RoBERTa + Verbal/Emoji Incongruity)
    detector = _get_sarcasm_detector()
    roberta_irony_prob = None
    if detector is not None:
        try:
            raw_res = detector(str(tweet)[:512])[0]
            p_raw = raw_res["score"] if "irony" in raw_res["label"].lower() else (1.0 - raw_res["score"])

            clean_txt = _strip_emojis(tweet)
            if clean_txt and clean_txt != str(tweet).strip():
                txt_res = detector(clean_txt[:512])[0]
                p_txt = txt_res["score"] if "irony" in txt_res["label"].lower() else (1.0 - txt_res["score"])
                roberta_irony_prob = max(p_raw, p_txt)
            else:
                roberta_irony_prob = p_raw
        except Exception:
            roberta_irony_prob = None

    lower_tw = str(tweet).lower()
    irony_phrases = [
        "oh great", "yeah right", "totally not", "best decision ever",
        "just what i needed", "just what we needed", "what a surprise",
        "love it when", "love when", "so glad", "wow thanks", "genius"
    ]
    has_irony_phrase = any(p in lower_tw for p in irony_phrases)

    pol = _polarity(tweet)
    neg_or_sarc_emoji = float(
        ev[EMOJI_EMO_IDX["sarcasm"]] + ev[EMOJI_EMO_IDX["anger"]] +
        ev[EMOJI_EMO_IDX["disgust"]] + ev[EMOJI_EMO_IDX["sadness"]]
    )
    incongruity_boost = 0.0
    if pol > 0.10 and (ss >= 0.25 or neg_or_sarc_emoji > 0):
        incongruity_boost += 0.28
    if has_irony_phrase:
        incongruity_boost += 0.22

    if roberta_irony_prob is not None:
        base_sarc = 0.30 * sarc_probs[1] + 0.55 * roberta_irony_prob + 0.15 * ss
        fused_sarc_1 = max(base_sarc, 0.85 * roberta_irony_prob) + incongruity_boost
    else:
        fused_sarc_1 = 0.60 * sarc_probs[1] + 0.40 * ss + incongruity_boost

    fused_sarc_1 = float(np.clip(fused_sarc_1, 0.0, 0.99))
    is_sarc = 1 if fused_sarc_1 >= 0.40 else 0
    sarc_probs = np.array([1.0 - fused_sarc_1, fused_sarc_1], dtype=np.float32)

    # 2. Calibrate Sentiment & Stance using VADER + Emoji Emotion vector
    emoji_pos = float(ev[EMOJI_EMO_IDX["joy"]] + ev[EMOJI_EMO_IDX["surprise"]] * 0.5)
    emoji_neg = float(ev[EMOJI_EMO_IDX["anger"]] + ev[EMOJI_EMO_IDX["disgust"]] + ev[EMOJI_EMO_IDX["sadness"]] + ev[EMOJI_EMO_IDX["fear"]])
    net_pol = np.clip(pol + 0.35 * (emoji_pos - emoji_neg), -1.0, 1.0)

    prior = np.zeros(5, dtype=np.float32)
    if net_pol > 0.45:     prior[4] = 1.0
    elif net_pol > 0.08:   prior[3] = 1.0
    elif net_pol >= -0.08: prior[2] = 1.0
    elif net_pol >= -0.45: prior[1] = 1.0
    else:                  prior[0] = 1.0

    sent_probs   = 0.60 * sent_probs + 0.40 * prior
    stance_probs = 0.60 * stance_probs + 0.40 * prior

    # 3. Align Emotion scores with strong explicit Emoji signals
    emo_align = {
        "anger": ev[EMOJI_EMO_IDX["anger"]],
        "disgust": ev[EMOJI_EMO_IDX["disgust"]],
        "fear": ev[EMOJI_EMO_IDX["fear"]],
        "joy": ev[EMOJI_EMO_IDX["joy"]],
        "sadness": ev[EMOJI_EMO_IDX["sadness"]],
        "surprise": ev[EMOJI_EMO_IDX["surprise"]],
    }
    for i, col in enumerate(EMOTION_COLS):
        if col in emo_align and emo_align[col] > 0:
            emo_probs[i] = min(1.0, max(emo_probs[i], 0.55 * emo_probs[i] + 0.45 * emo_align[col]))

    stance = STANCE_LABELS[int(np.argmax(stance_probs))]
    stance_conf = round(float(np.max(stance_probs)), 3)
    sentiment = SENTIMENT_LABELS[int(np.argmax(sent_probs))]
    sentiment_conf = round(float(np.max(sent_probs)), 3)
    sarcasm = SARCASM_LABELS[is_sarc]
    sarcasm_conf = round(float(fused_sarc_1 if is_sarc == 1 else (1.0 - fused_sarc_1)), 3)

    return {
        "stance": stance,
        "stance_conf": stance_conf,
        "stance_dist": {STANCE_LABELS[i]: round(float(stance_probs[i]), 3) for i in range(N_STANCE)},
        "sentiment": sentiment,
        "sentiment_conf": sentiment_conf,
        "detected_emotions": {
            EMOTION_COLS[i]: round(float(emo_probs[i]), 3)
            for i in range(N_EMOTIONS) if emo_probs[i] >= threshold
        },
        "all_emotion_scores": {
            EMOTION_COLS[i]: round(float(emo_probs[i]), 3)
            for i in range(N_EMOTIONS)
        },
        "sarcasm": sarcasm,
        "sarcasm_conf": sarcasm_conf,
        "sarcasm_prob": round(float(fused_sarc_1), 3),
        "emoji_sarcasm_signal": round(ss, 3),
        "emoji_emotion_dist": {
            EMOJI_EMOTION_LABELS[i]: round(float(ev[i]), 3)
            for i in range(len(EMOJI_EMOTION_LABELS))
        },
    }


def analyse_tweet(tweet: str, model: Model,
                  tokenizer: Tokenizer, max_len: int = 60,
                  threshold: float = 0.35) -> dict:
    # 1. Full prediction (Text + Emojis)
    full_res = _single_forward_pass(tweet, model, tokenizer, max_len, threshold)

    # 2. Cross-task True Intent reasoning
    true_intent = _synthesize_true_intent(
        full_res["stance"], full_res["sentiment"],
        full_res["sarcasm"], full_res["sarcasm_conf"]
    )

    # 3. Ablation prediction (Emojis stripped) to measure exact emoji impact
    stripped_text = _strip_emojis(tweet)
    has_emojis = (stripped_text != tweet.strip()) and len(stripped_text) > 0
    if has_emojis:
        no_emoji_res = _single_forward_pass(stripped_text, model, tokenizer, max_len, threshold)
        sarcasm_delta = round(full_res["sarcasm_prob"] - no_emoji_res["sarcasm_prob"], 3)
    else:
        no_emoji_res = None
        sarcasm_delta = 0.0

    result = {"tweet": tweet, **full_res, "true_intent": true_intent}
    result["ablation"] = {
        "has_emojis": has_emojis,
        "stripped_tweet": stripped_text,
        "no_emoji_sarcasm": no_emoji_res["sarcasm"] if no_emoji_res else full_res["sarcasm"],
        "no_emoji_sarcasm_prob": no_emoji_res["sarcasm_prob"] if no_emoji_res else full_res["sarcasm_prob"],
        "no_emoji_sentiment": no_emoji_res["sentiment"] if no_emoji_res else full_res["sentiment"],
        "sarcasm_delta": sarcasm_delta
    }
    return result


if __name__ == "__main__":

    TRAIN_PATH  = r"2018-E-c-En-train.txt"
    TEST_PATH   = r"2018-E-c-En-test.txt"
    GLOVE_PATH  = None
    EMOJI_EXCEL = r"emoji_mapping.xlsx"

    model, tokenizer, history, results, predictions, artifacts = run_pipeline(
        train_path    = TRAIN_PATH,
        test_path     = TEST_PATH,
        glove_path    = GLOVE_PATH,
        emoji_excel   = EMOJI_EXCEL,
        max_words     = 20000,
        max_len       = 60,
        embedding_dim = 300,
        epochs        = 17,
        batch_size    = 32,
        threshold     = 0.35,
        val_split     = 0.10,
    )

    print("\n" + "="*60)
    print("  SINGLE TWEET ANALYSIS DEMO  (all 4 tasks)")
    print("="*60)
    demo_tweets = [
        "Oh great, another lockdown 🙃 just what we needed.",
        "I am so grateful for the vaccine! 🎉❤️ Fully support it.",
        "This policy is absolutely terrible and must be stopped 😡🤬",
        "Feeling really anxious about the results 😨",
        "Best decision ever, totally not regretting this 😒",
    ]
    for tw in demo_tweets:
        res = analyse_tweet(tw, model, tokenizer)
        print(f"\n  Tweet       : {res['tweet']}")
        print(f"  Stance      : {res['stance']}  (conf={res['stance_conf']})")
        print(f"  Sentiment   : {res['sentiment']}  (conf={res['sentiment_conf']})")
        print(f"  True Intent : {res['true_intent']['true_sentiment']}")
        print(f"  Emotions    : {list(res['detected_emotions'].keys())}")
        print(f"  Sarcasm     : {res['sarcasm']}  (conf={res['sarcasm_conf']})")
        print(f"  Emoji sig   : sarcasm={res['emoji_sarcasm_signal']} (delta={res['ablation']['sarcasm_delta']})")
