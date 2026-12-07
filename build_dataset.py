"""Build the raw tabular dataset of Russian academic texts (Human vs AI) for M&MSA Labs 1-3.

Input: 5 JSONL corpora in ./data/ (CyberLeninka articles, university law theses,
       GigaChat 3.1, YandexGPT 5 Lite, Qwen 3.8).
Output:
  - ./data/ai_human_academic_raw.csv   (1,949 rows x 25 columns)
  - ./data/split_indices.npz           (fixed 80/20 stratified train/test split)
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

CORPORA = [
    ("human.jsonl", "human_article", 0),
    ("human_theses.jsonl", "human_thesis", 0),
    ("ai_gigachat31.jsonl", "gigachat", 1),
    ("ai_yandexgpt5lite.jsonl", "yandexgpt", 1),
    ("ai_qwen38.jsonl", "qwen", 1),
]

WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.I | re.U)
CYR_RE = re.compile(r"[а-яё]", re.I)
ALPHA_RE = re.compile(r"[а-яёa-z]", re.I)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9«\"(])")

CLICHES = [
    "следует отметить", "важно отметить", "необходимо отметить", "стоит отметить",
    "необходимо подчеркнуть", "таким образом", "в рамках данного", "в современных условиях",
    "играет важную роль", "играет ключевую роль", "представляет собой", "является одним из",
    "в целом", "в свою очередь", "вместе с тем", "в частности", "особое внимание",
    "немаловажным", "ключевым", "ключевую", "комплексн", "эффективн", "обеспечени",
    "позволяет", "способствует", "направлен", "с одной стороны", "с другой стороны",
    "кроме того", "не менее важн", "на сегодняшний день", "в заключение", "подводя итог",
]
NOMINAL_RE = re.compile(r"\b[а-яё]+(ость|ение|ание|ция|ство|изм)\b", re.I)
ENUM_RE = re.compile(
    r"\b(во-первых|во-вторых|в-третьих|в-четвертых|в-четвёртых|кроме того|"
    r"помимо этого|наконец|с одной стороны|с другой стороны)\b",
    re.I,
)
SUMMARY_RE = re.compile(
    r"\b(таким образом|итак|следовательно|в итоге|подводя итог|в заключение|"
    r"резюмируя|в целом|обобщая|можно сделать вывод|из этого следует)\b",
    re.I,
)
SPECIFIC_RE = re.compile(
    r"№\s*\S+|\bст\.\s*\d|\bстать[иейя]\s+\d|\b\d{1,2}\.\d{1,2}\.\d{2,4}\b|"
    r"\b(19|20)\d{2}\b|\b\d+[.,]?\d*\s*%|\bдел[оау]\s+№|\bп\.\s*\d|\bч\.\s*\d",
    re.I,
)


def shannon_entropy(items: list[str]) -> float:
    n = len(items)
    if n == 0:
        return np.nan
    counts = Counter(items)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def slice_human_excerpt(text: str, rng: np.random.Generator, ai_lengths: np.ndarray) -> str:
    """Take a length-matched body excerpt from long human articles/theses
    to avoid trivial document-length leakage while preserving real PDF artifacts."""
    target_len = int(rng.choice(ai_lengths))
    if len(text) <= target_len + 500:
        return text
    # Start 25%-45% into the document to skip title/abstract/TOC
    start_frac = float(rng.uniform(0.25, 0.45))
    start = int(len(text) * start_frac)
    # Snap start to a whitespace boundary
    space_idx = text.find(" ", start)
    if space_idx != -1 and space_idx - start < 200:
        start = space_idx + 1
    end = min(len(text), start + target_len)
    end_space = text.rfind(" ", start, end)
    if end_space != -1 and end - end_space < 200:
        end = end_space
    return text[start:end].strip()


def extract_features(text: str) -> dict[str, float]:
    clean_ws = re.sub(r"\s+", " ", text).strip()
    words = WORD_RE.findall(clean_ws)
    n_words = len(words)
    low_words = [w.lower() for w in words]
    low_text = clean_ws.lower()

    sents = [s.strip() for s in SENT_SPLIT_RE.split(clean_ws) if len(s.strip()) >= 15]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents] if sents else []

    word_lens = [len(w) for w in words]
    freq = Counter(low_words)
    hapax = sum(1 for c in freq.values() if c == 1)

    alpha_chars = ALPHA_RE.findall(clean_ws)
    cyr_chars = CYR_RE.findall(clean_ws)
    cyrillic_ratio = len(cyr_chars) / len(alpha_chars) if alpha_chars else np.nan

    # Distance between consecutive occurrences of clichés / references -> natural NaN when < 2
    n_commas = clean_ws.count(",")
    words_per_comma = (n_words / n_commas) if n_commas >= 1 else np.nan

    # Sentence length variability (NaN if fewer than 3 sentences)
    sent_len_mean = float(np.mean(sent_lens)) if sent_lens else np.nan
    sent_len_std = float(np.std(sent_lens, ddof=1)) if len(sent_lens) >= 3 else np.nan

    # Uppercase ratio (catches ALL-CAPS headers / abbreviations / PDF noise)
    upper_ratio = sum(1 for c in clean_ws if c.isupper()) / max(1, len(alpha_chars))

    # Mean length of parenthetical expressions (NaN if no parentheses in text -> natural missingness!)
    parens = re.findall(r"\(([^()]{1,200})\)", clean_ws)
    mean_paren_len = float(np.mean([len(p) for p in parens])) if parens else np.nan

    return {
        # Continuous features (15)
        "mean_word_len": float(np.mean(word_lens)) if word_lens else np.nan,
        "long_word_ratio": sum(1 for l in word_lens if l >= 10) / max(1, n_words),
        "mean_sent_len": sent_len_mean,
        "sent_len_std": sent_len_std,
        "ttr": len(freq) / max(1, n_words),
        "hapax_ratio": hapax / max(1, n_words),
        "nominal_ratio": len(NOMINAL_RE.findall(low_text)) / max(1, n_words),
        "comma_rate": n_commas / max(1, n_words),
        "words_per_comma": words_per_comma,
        "digit_ratio": sum(c.isdigit() for c in clean_ws) / max(1, len(clean_ws)),
        "upper_ratio": upper_ratio,
        "cyrillic_ratio": cyrillic_ratio,
        "char_entropy": shannon_entropy(list(low_text)),
        "word_entropy": shannon_entropy(low_words),
        "mean_paren_len": mean_paren_len,
        # Discrete features (7)
        "sent_count": len(sents),
        "cliche_count": sum(low_text.count(c) for c in CLICHES),
        "enum_count": len(ENUM_RE.findall(low_text)),
        "summary_count": len(SUMMARY_RE.findall(low_text)),
        "specific_ref_count": len(SPECIFIC_RE.findall(low_text)),
        "has_yo": int(("ё" in clean_ws) or ("Ё" in clean_ws)),
        "has_quotes": int(("«" in clean_ws) or ('"' in clean_ws)),
    }


def main() -> None:
    missing = [name for name, _, _ in CORPORA if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError("Source corpora are not included. Missing: " + ", ".join(missing) + ". The notebooks can run from the committed CSV and split without rebuilding them.")
    rng = np.random.default_rng(42)

    # First collect AI character lengths for length-matching human excerpts
    ai_lengths = []
    for fname, _, label in CORPORA:
        if label == 1:
            with (DATA_DIR / fname).open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        ai_lengths.append(len(json.loads(line).get("text", "")))
    ai_lengths = np.array(ai_lengths, dtype=int)

    rows = []
    for fname, source_model, label in CORPORA:
        path = DATA_DIR / fname
        with path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw_text = rec.get("text", "")
                if label == 0:
                    excerpt = slice_human_excerpt(raw_text, rng, ai_lengths)
                else:
                    excerpt = raw_text
                feats = extract_features(excerpt)
                feats["doc_id"] = f"{source_model}_{idx:04d}"
                feats["source_model"] = source_model
                feats["is_ai"] = label
                rows.append(feats)

    df = pd.DataFrame(rows)
    # Reorder columns: metadata, continuous, discrete, target
    meta_cols = ["doc_id", "source_model"]
    target_col = ["is_ai"]
    feat_cols = [c for c in df.columns if c not in meta_cols + target_col]
    df = df[meta_cols + feat_cols + target_col]

    out_csv = DATA_DIR / "ai_human_academic_raw.csv"
    df.to_csv(out_csv, index=False)

    # Create fixed 80/20 stratified train/test split by source_model (ensures all 5 subgroups match)
    from sklearn.model_selection import train_test_split
    all_idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        all_idx, test_size=0.20, random_state=42, stratify=df["source_model"]
    )
    np.savez(DATA_DIR / "split_indices.npz", train_idx=train_idx, test_idx=test_idx)

    print(f"Saved {out_csv} with shape {df.shape}")
    print(f"Class balance: {df['is_ai'].value_counts().to_dict()}")
    print(f"Subgroups: {df['source_model'].value_counts().to_dict()}")
    print("\nMissing values per column:")
    na = df[feat_cols].isna().sum()
    print(na[na > 0] if (na > 0).any() else "None")
    print(f"\nTrain/Test sizes: {len(train_idx)} / {len(test_idx)}")


if __name__ == "__main__":
    main()
