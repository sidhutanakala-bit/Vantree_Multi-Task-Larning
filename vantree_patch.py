import pandas as pd
import extended_vantree as _base


def load_emoji_map_from_excel(path: str):
    raw = pd.read_excel(path, header=None)
    header_row = None
    for i in range(min(10, len(raw))):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
        if "emoji" in cells:
            header_row = i
            break
    if header_row is None:
        print("  Could not find an 'Emoji' column - keeping the built-in emoji map")
        return

    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(c).strip().lower().replace(" ", "_")
                  for c in raw.iloc[header_row].tolist()]

    new_map = {}
    for _, row in df.iterrows():
        em = str(row.get("emoji", "")).strip()
        if not em or em.lower() == "nan":
            continue
        cat = str(row.get("emotion_category", row.get("category", "neutral")))
        cat = cat.strip().lower()
        try:
            sar = float(row.get("sarcasm_score", row.get("sarcasm", 0.0)))
        except (ValueError, TypeError):
            sar = 0.0
        new_map[em] = (cat, sar)

    if not new_map:
        print("  The Excel file had no emojis - keeping the built-in emoji map")
        return

    _base.EMOJI_MAP.clear()
    _base.EMOJI_MAP.update(new_map)
    print(f"  Loaded {len(new_map)} emojis from {path}")


_base.load_emoji_map_from_excel = load_emoji_map_from_excel

_orig_run = _base.run_pipeline


def run_pipeline_patched(*args, **kwargs):
    out = _orig_run(*args, **kwargs)

    # Your version of run_pipeline may already return 6 values.
    # If so, pass them on unchanged (this is what crashed before).
    if len(out) >= 6:
        return out[:6]

    # Older version: it returns 5 values, so add the 6th (artifacts).
    model, tokenizer, history, results, out_df = out
    artifacts = {
        "df_train":          getattr(_base, "_last_df_train",          None),
        "y_train_stance":    getattr(_base, "_last_y_train_stance",    None),
        "y_train_sentiment": getattr(_base, "_last_y_train_sentiment", None),
        "y_train_emotion":   getattr(_base, "_last_y_train_emotion",   None),
        "y_train_sarcasm":   getattr(_base, "_last_y_train_sarcasm",   None),
    }
    return model, tokenizer, history, results, out_df, artifacts


_base.run_pipeline = run_pipeline_patched