"""
Utility functions:
  - Vocabulary building and encoding/decoding
  - Resume skill extraction
  - Dataset loading helpers
"""
import re
import random
import pandas as pd


# ── Special tokens ────────────────────────────────────────────────────────────
PAD_TOKEN = "<pad>"   # 0
UNK_TOKEN = "<unk>"   # 1
SOS_TOKEN = "<sos>"   # 2  (start of sequence)
EOS_TOKEN = "<eos>"   # 3  (end of sequence)

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]


# ── Vocabulary ────────────────────────────────────────────────────────────────
def build_vocab(texts: list[str]) -> tuple[dict, dict]:
    """
    Builds word-level vocabulary from a list of texts.
    Returns (word2idx, idx2word).
    """
    word2idx: dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
    for text in texts:
        for token in tokenize(text):
            if token not in word2idx:
                word2idx[token] = len(word2idx)
    idx2word = {idx: word for word, idx in word2idx.items()}
    return word2idx, idx2word


def tokenize(text: str) -> list[str]:
    """Lowercase and strip all punctuation including '?'."""
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9'\- ]", " ", text)
    return text.split()


def encode(text: str, word2idx: dict, add_sos: bool = False,
           add_eos: bool = False) -> list[int]:
    unk = word2idx[UNK_TOKEN]
    tokens = tokenize(text)
    ids = [word2idx.get(t, unk) for t in tokens]
    if add_sos:
        ids = [word2idx[SOS_TOKEN]] + ids
    if add_eos:
        ids = ids + [word2idx[EOS_TOKEN]]
    return ids


def decode(ids: list[int], idx2word: dict) -> str:
    skip = {PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN}
    return " ".join(idx2word.get(i, UNK_TOKEN) for i in ids
                    if idx2word.get(i, UNK_TOKEN) not in skip)


def pad_sequence(seq: list[int], max_len: int, pad_idx: int = 0) -> list[int]:
    return seq[:max_len] + [pad_idx] * max(0, max_len - len(seq))


# ── Dataset loading ───────────────────────────────────────────────────────────
def load_general_questions(filepath: str = "dataset/general_questions.csv") -> pd.DataFrame:
    return pd.read_csv(filepath)


def load_resume_questions(filepath: str = "dataset/resume_questions.csv") -> pd.DataFrame:
    return pd.read_csv(filepath)


# ── Resume skill extraction ───────────────────────────────────────────────────
def extract_skills_from_resume(resume_text: str, resume_df: pd.DataFrame) -> list[str]:
    """
    Scans resume text for skills present in the resume_questions dataset.
    Returns up to 3 matched skill labels (shuffled for variety).
    """
    resume_lower = resume_text.lower()
    resume_words = set(re.sub(r"[^a-z0-9]", " ", resume_lower).split())

    noise = {
        "using", "development", "optimization", "engineering", "software",
        "backend", "api", "with", "built", "and", "the", "for", "based",
    }

    found: list[str] = []
    for skill in resume_df["Skill"].unique():
        skill_str = str(skill).lower()
        if skill_str in resume_lower:
            found.append(str(skill))
            continue
        keywords = [
            w for w in re.sub(r"[^a-z0-9]", " ", skill_str).split()
            if len(w) >= 3 and w not in noise
        ]
        if keywords and all(k in resume_words for k in keywords):
            found.append(str(skill))

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for s in found:
        if s not in seen:
            seen.add(s)
            unique.append(s)

    if not unique:
        return []

    random.shuffle(unique)
    return unique[:3]
