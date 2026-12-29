import os
import sys
import pickle
import numpy as np
import webbrowser
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vantree_patch
from extended_vantree import (
    run_pipeline, analyse_tweet,
    EMOTION_COLS, STANCE_LABELS, SENTIMENT_LABELS,
    SARCASM_LABELS, EMOJI_EMOTION_LABELS,
    load_emoji_map_from_excel,
)

from flask import Flask, request, jsonify, send_from_directory
from tensorflow.keras.preprocessing.sequence import pad_sequences

TRAIN_PATH  = r"2018-E-c-En-train.txt"
TEST_PATH   = r"2018-E-c-En-test.txt"
GLOVE_PATH  = None
EMOJI_EXCEL = r"emoji_mapping.xlsx"
MODEL_KERAS = "vantree_model.keras"
MODEL_CACHE = "vantree_model_cache.pkl"
MAX_LEN     = 60
THRESHOLD   = 0.35


def train_and_cache():
    if os.path.exists(EMOJI_EXCEL):
        print(f"\n  Loading emoji map from {EMOJI_EXCEL} ...")
        load_emoji_map_from_excel(EMOJI_EXCEL)
    else:
        print(f"\n  emoji_mapping.xlsx not found — using built-in emoji map")

    model, tokenizer, history, results, _, artifacts = run_pipeline(
        train_path=TRAIN_PATH, test_path=TEST_PATH, glove_path=GLOVE_PATH,
        max_words=20000, max_len=MAX_LEN, embedding_dim=300,
        epochs=17, batch_size=32, threshold=THRESHOLD, val_split=0.10,
    )

    model.save(MODEL_KERAS)
    with open(MODEL_CACHE, "wb") as f:
        pickle.dump({"tokenizer": tokenizer, "results": results,
                     "history": history.history}, f)
    return model, tokenizer, results


def load_cached():
    from tensorflow.keras.models import load_model
    print("\n  Loading cached model ...")
    model = load_model(MODEL_KERAS, compile=False)
    with open(MODEL_CACHE, "rb") as f:
        cache = pickle.load(f)
    return model, cache["tokenizer"], cache["results"]


app = Flask(__name__, static_folder="web_ui", static_url_path="")
_model     = None
_tokenizer = None
_results   = None


@app.route("/")
def index():
    return send_from_directory("web_ui", "index.html")


@app.route("/api/results")
def api_results():
    if _results is None:
        return jsonify({"error": "model not loaded"}), 503
    return jsonify(_results)


@app.route("/api/analyse", methods=["POST"])
def api_analyse():
    data  = request.get_json(force=True)
    tweet = data.get("tweet", "").strip()
    if not tweet:
        return jsonify({"error": "empty tweet"}), 400
    result = analyse_tweet(tweet, _model, _tokenizer,
                           max_len=MAX_LEN, threshold=THRESHOLD)
    return jsonify(result)


@app.route("/api/batch", methods=["POST"])
def api_batch():
    data   = request.get_json(force=True)
    tweets = data.get("tweets", [])
    if not tweets:
        return jsonify({"error": "no tweets provided"}), 400
    out = [analyse_tweet(t, _model, _tokenizer, max_len=MAX_LEN, threshold=THRESHOLD)
           for t in tweets[:50]]
    return jsonify(out)


def open_browser():
    time.sleep(1.8)
    webbrowser.open("http://localhost:5050")


if __name__ == "__main__":
    use_cache = (
        os.path.exists(MODEL_KERAS) and
        os.path.exists(MODEL_CACHE) and
        "--retrain" not in sys.argv
    )

    if use_cache:
        _model, _tokenizer, _results = load_cached()
    else:
        _model, _tokenizer, _results = train_and_cache()

    os.makedirs("web_ui", exist_ok=True)

    print("\n" + "="*60)
    print("  Web interface → http://localhost:5050")
    print("  Press Ctrl+C to stop the server")
    print("="*60 + "\n")

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host="0.0.0.0", port=5050, debug=False)
