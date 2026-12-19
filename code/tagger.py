"""Edit tagger: pretrained Arabic encoder (optionally truncated) + linear or BiGRU head.

Labels sit on the first sub-word of each word; other sub-words are ignored (-100).
"""
import math, time, random
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MAX_LEN = 128
TOPK = 64  # logits kept per word for post-hoc calibration


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


class Tagger(nn.Module):
    def __init__(self, enc_name, n_tags, head='linear', n_layers=None, gru_hidden=128, dropout=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(enc_name)
        if n_layers is not None and n_layers < self.enc.config.num_hidden_layers:
            self.enc.encoder.layer = self.enc.encoder.layer[:n_layers]
            self.enc.config.num_hidden_layers = n_layers
        h = self.enc.config.hidden_size
        self.head_type = head
        self.drop = nn.Dropout(dropout)
        if head == 'bigru':
            self.gru = nn.GRU(h, gru_hidden, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * gru_hidden, n_tags)
        else:
            self.out = nn.Linear(h, n_tags)

    def forward(self, input_ids, attention_mask, word_index):
        """word_index: (B, W) sub-word position of each word's first piece (0 = pad)."""
        x = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = torch.gather(x, 1, word_index.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        x = self.drop(x)
        if self.head_type == 'bigru':
            x, _ = self.gru(x)
        return self.out(x)


def encode(tok, segs, labels=None):
    """segs: list of word lists. Returns list of dict examples (truncated to MAX_LEN)."""
    ex = []
    for k, words in enumerate(segs):
        ids = [tok.cls_token_id]; first = []
        for w in words:
            p = tok.encode(w, add_special_tokens=False) or [tok.unk_token_id]
            if len(ids) + len(p) >= MAX_LEN - 1:
                break
            first.append(len(ids)); ids.extend(p)
        ids.append(tok.sep_token_id)
        e = dict(ids=ids, first=first, n_words=len(words))
        if labels is not None:
            e['lab'] = labels[k][:len(first)]
        ex.append(e)
    return ex


def collate(batch):
    L = max(len(b['ids']) for b in batch); Wn = max(max(1, len(b['first'])) for b in batch)
    ids = torch.zeros(len(batch), L, dtype=torch.long); am = torch.zeros_like(ids)
    wi = torch.zeros(len(batch), Wn, dtype=torch.long); lab = torch.full((len(batch), Wn), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['ids'])] = torch.tensor(b['ids']); am[i, :len(b['ids'])] = 1
        if b['first']:
            wi[i, :len(b['first'])] = torch.tensor(b['first'])
        if 'lab' in b and b['lab']:
            lab[i, :len(b['lab'])] = torch.tensor(b['lab'])
    return ids, am, wi, lab


def batches(ex, bs, shuffle, rng=None):
    idx = list(range(len(ex)))
    if shuffle:
        rng.shuffle(idx)
    else:  # length-sorted for fast inference
        idx.sort(key=lambda i: len(ex[i]['ids']))
    for s in range(0, len(idx), bs):
        yield idx[s:s + bs]


def train(model, ex_tr, epochs, bs=32, lr_enc=5e-5, lr_head=1e-3, seed=0, log=print, max_steps=None):
    set_seed(seed); rng = random.Random(seed)
    head_params = [p for n, p in model.named_parameters() if not n.startswith('enc.')]
    opt = torch.optim.AdamW([{'params': model.enc.parameters(), 'lr': lr_enc},
                             {'params': head_params, 'lr': lr_head}], weight_decay=0.01)
    steps = epochs * math.ceil(len(ex_tr) / bs) if max_steps is None else max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps))
    lossf = nn.CrossEntropyLoss(ignore_index=-100)
    model.train(); step = 0; t0 = time.time()
    for ep in range(epochs):
        for bi in batches(ex_tr, bs, True, rng):
            ids, am, wi, lab = collate([ex_tr[i] for i in bi])
            logits = model(ids, am, wi)
            loss = lossf(logits.reshape(-1, logits.size(-1)), lab.reshape(-1))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                log(f'ep{ep} step{step}/{steps} loss {loss.item():.4f} {time.time()-t0:.0f}s')
            if step >= steps:
                return time.time() - t0
    return time.time() - t0


@torch.no_grad()
def predict_topk(model, ex, bs=64, k=TOPK):
    """Returns per-segment arrays: topk ids (W,k) int32, topk logits (W,k) float16, and exact
    full-vocabulary logsumexp (W,) float32 at T=1."""
    model.eval(); out = [None] * len(ex)
    for bi in batches(ex, bs, False):
        ids, am, wi, _ = collate([ex[i] for i in bi])
        lg = model(ids, am, wi).float()
        lse = torch.logsumexp(lg, -1)
        v, ix = lg.topk(min(k, lg.size(-1)), -1)
        for r, i in enumerate(bi):
            n = len(ex[i]['first'])
            out[i] = (ix[r, :n].numpy().astype(np.int32), v[r, :n].numpy().astype(np.float16), lse[r, :n].numpy())
    return out
