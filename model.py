"""
Seq2Seq LSTM with Bahdanau Attention — trained from scratch.

Architecture:
  Encoder  : Bidirectional LSTM  (reads skill/context tokens)
  Attention: Bahdanau (additive) (focuses on relevant encoder positions)
  Decoder  : Unidirectional LSTM (generates question tokens one at a time)

No pre-trained weights. No external API. Fully local.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Merge bidirectional states into single hidden_dim vector for decoder
        self.hidden_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.cell_proj   = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: (batch, src_len)
        embedded = self.dropout(self.embedding(x))           # (batch, src_len, embed_dim)
        outputs, (hidden, cell) = self.lstm(embedded)        # outputs: (batch, src_len, hidden*2)

        # Concatenate forward/backward last-layer hidden & cell
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (batch, hidden*2)
        cell   = torch.cat([cell[-2],   cell[-1]],   dim=1)

        hidden = torch.tanh(self.hidden_proj(hidden)).unsqueeze(0)  # (1, batch, hidden)
        cell   = torch.tanh(self.cell_proj(cell)).unsqueeze(0)

        return outputs, hidden, cell


class BahdanauAttention(nn.Module):
    """Additive attention (Bahdanau et al., 2015)."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 3, hidden_dim)
        self.v    = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor):
        # decoder_hidden  : (batch, hidden_dim)
        # encoder_outputs : (batch, src_len, hidden_dim*2)
        src_len = encoder_outputs.size(1)
        hidden  = decoder_hidden.unsqueeze(1).repeat(1, src_len, 1)  # (batch, src_len, hidden)
        energy  = torch.tanh(self.attn(torch.cat([hidden, encoder_outputs], dim=2)))
        scores  = self.v(energy).squeeze(2)                          # (batch, src_len)
        return F.softmax(scores, dim=1)                              # (batch, src_len)


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(hidden_dim)
        # LSTM input = embedding + attention context (hidden*2 from bidirectional encoder)
        self.lstm = nn.LSTM(
            embed_dim + hidden_dim * 2, hidden_dim, num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Output projection: concat [lstm_out, context, embedding]
        self.fc_out  = nn.Linear(hidden_dim + hidden_dim * 2 + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token: torch.Tensor, hidden: torch.Tensor,
                cell: torch.Tensor, encoder_outputs: torch.Tensor):
        # token: (batch,) scalar token ids
        token    = token.unsqueeze(1)                                # (batch, 1)
        embedded = self.dropout(self.embedding(token))               # (batch, 1, embed_dim)

        attn_w   = self.attention(hidden.squeeze(0), encoder_outputs)  # (batch, src_len)
        context  = torch.bmm(attn_w.unsqueeze(1), encoder_outputs)    # (batch, 1, hidden*2)

        lstm_in  = torch.cat([embedded, context], dim=2)            # (batch, 1, embed+hidden*2)
        out, (hidden, cell) = self.lstm(lstm_in, (hidden, cell))    # out: (batch, 1, hidden)

        prediction = self.fc_out(
            torch.cat([out, context, embedded], dim=2)
        ).squeeze(1)                                                 # (batch, vocab_size)

        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    """Wraps Encoder + Decoder with teacher-forcing training and greedy inference."""

    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device  = device

    def forward(self, src: torch.Tensor, trg: torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        batch_size     = src.size(0)
        trg_len        = trg.size(1)
        trg_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        encoder_outputs, hidden, cell = self.encoder(src)

        # First decoder input is always <sos>
        token = trg[:, 0]

        for t in range(1, trg_len):
            pred, hidden, cell = self.decoder(token, hidden, cell, encoder_outputs)
            outputs[:, t] = pred
            top1  = pred.argmax(1)
            token = trg[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1

        return outputs

    @torch.no_grad()
    def generate(self, src: torch.Tensor, idx2word: dict,
                 sos_idx: int, eos_idx: int,
                 max_len: int = 25, temperature: float = 0.8) -> str:
        """Temperature-sampled decoding for varied output at inference time."""
        self.eval()
        encoder_outputs, hidden, cell = self.encoder(src)
        token = torch.tensor([sos_idx], device=self.device)

        words = []
        for _ in range(max_len):
            pred, hidden, cell = self.decoder(token, hidden, cell, encoder_outputs)
            # Temperature sampling for diversity
            probs = F.softmax(pred.squeeze(0) / temperature, dim=0)
            token = torch.multinomial(probs, 1)

            word = idx2word.get(token.item(), "<unk>")
            if word == "<eos>":
                break
            if word not in ("<pad>", "<unk>", "<sos>"):
                words.append(word)

        return " ".join(words)
