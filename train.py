"""
Training script for the Seq2Seq LSTM with Bahdanau Attention.

Dataset  : dataset/resume_questions.csv
           Input  = Skill label (e.g. "React development")
           Target = Deep interview question (e.g. "How does React Virtual DOM work?")

Model    : Seq2Seq (Encoder + BahdanauAttention + Decoder) — trained from scratch.
No pre-trained weights. No external API.
"""
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from model import Encoder, Decoder, Seq2Seq
from utils import build_vocab, encode, pad_sequence, load_resume_questions

# ── Hyperparameters ───────────────────────────────────────────────────────────
EMBED_DIM   = 128
HIDDEN_DIM  = 256
NUM_LAYERS  = 1
DROPOUT     = 0.35
EPOCHS      = 80
LR          = 0.001
CLIP        = 1.0          # gradient clipping
MAX_SRC_LEN = 20           # max input (skill) tokens
MAX_TRG_LEN = 30           # max output (question) tokens
TF_RATIO    = 0.6          # teacher forcing ratio


def build_dataset(df: pd.DataFrame, word2idx: dict):
    """Encode all input/target pairs and pad to fixed length."""
    pairs = []
    for _, row in df.iterrows():
        src = encode(str(row["Skill"]), word2idx, add_sos=True, add_eos=True)
        trg = encode(str(row["Deep Question"]), word2idx, add_sos=True, add_eos=True)
        src = pad_sequence(src, MAX_SRC_LEN)
        trg = pad_sequence(trg, MAX_TRG_LEN)
        pairs.append((src, trg))
    return pairs


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    df = load_resume_questions()
    all_texts = df["Skill"].astype(str).tolist() + df["Deep Question"].astype(str).tolist()
    word2idx, idx2word = build_vocab(all_texts)
    vocab_size = len(word2idx)
    print(f"Vocabulary size : {vocab_size}")
    print(f"Training samples: {len(df)}")

    pairs  = build_dataset(df, word2idx)
    sos_idx = word2idx["<sos>"]
    eos_idx = word2idx["<eos>"]
    pad_idx = word2idx["<pad>"]

    # ── 2. Build model ────────────────────────────────────────────────────────
    encoder = Encoder(vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)
    decoder = Decoder(vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)
    model   = Seq2Seq(encoder, decoder, device).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # ── 3. Training setup ─────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # ── 4. Training loop ──────────────────────────────────────────────────────
    print("\nTraining Seq2Seq with Bahdanau Attention...")
    print("-" * 50)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(pairs)
        total_loss = 0.0

        for src_ids, trg_ids in pairs:
            src = torch.tensor([src_ids], dtype=torch.long).to(device)  # (1, src_len)
            trg = torch.tensor([trg_ids], dtype=torch.long).to(device)  # (1, trg_len)

            optimizer.zero_grad()
            output = model(src, trg, teacher_forcing_ratio=TF_RATIO)
            # output: (1, trg_len, vocab_size)  — skip the <sos> position (index 0)
            output = output[:, 1:].reshape(-1, vocab_size)  # ((trg_len-1), vocab_size)
            target = trg[:, 1:].reshape(-1)                 # (trg_len-1,)

            loss = criterion(output, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        if epoch % 10 == 0:
            avg_loss = total_loss / len(pairs)
            print(f"Epoch {epoch:>3}/{EPOCHS}  |  Loss: {avg_loss:.4f}")

    # ── 5. Quick generation samples ───────────────────────────────────────────
    print("\nSample generations (greedy):")
    model.eval()
    sample_skills = df["Skill"].sample(min(4, len(df))).tolist()
    for skill in sample_skills:
        src_ids = encode(skill, word2idx, add_sos=True, add_eos=True)
        src_ids = pad_sequence(src_ids, MAX_SRC_LEN)
        src     = torch.tensor([src_ids], dtype=torch.long).to(device)
        question = model.generate(src, idx2word, sos_idx, eos_idx, temperature=0.7)
        print(f"  Skill    : {skill}")
        print(f"  Generated: {question}")
        print()

    # ── 6. Save ───────────────────────────────────────────────────────────────
    os.makedirs("saved_model", exist_ok=True)
    save_path = "saved_model/model.pth"
    model.to("cpu")
    torch.save({
        "state_dict": model.state_dict(),
        "word2idx":   word2idx,
        "idx2word":   idx2word,
        "config": {
            "vocab_size": vocab_size,
            "embed_dim":  EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "dropout":    DROPOUT,
            "max_src_len": MAX_SRC_LEN,
            "max_trg_len": MAX_TRG_LEN,
        },
    }, save_path)
    print(f"Model saved -> {save_path}")


if __name__ == "__main__":
    train()
