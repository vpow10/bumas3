"""Per-token statistics of a causal LM on a record, in the exact training formats of BUMAS-mini.

For every scored token t we keep: lp (log p of the true token), mu and sd (mean and std of log p(v) under the
predictive distribution, needed by Min-K%++) and ent (entropy). Everything else is computed later on CPU.
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bumas.data import MODEL_DIR, REF_DIR

sys.path.insert(0, str(MODEL_DIR))
import openbumas  # noqa: E402  (shipped with the task: model definition and training formats)

WINDOW = 2048        # S1 packed texts into 2048-token chunks
STRIDE = 1536        # long texts: next window starts here, the first 512 tokens are context only
HEAD_CHUNK = 512     # positions per lm_head call (keeps the 152k-vocab logits small)


def load_target(device="cuda"):
    return openbumas.BUMASMini.load(MODEL_DIR, dtype=torch.bfloat16).to(device).eval()


def load_reference(device="cuda"):
    llm = AutoModelForCausalLM.from_pretrained(REF_DIR, dtype=torch.bfloat16).to(device).eval()
    return llm, AutoTokenizer.from_pretrained(REF_DIR)


def token_stats(lm_head, hidden, targets):
    """hidden: (L, d) states predicting targets (L,). Returns float16 array (L, 4): lp, mu, sd, ent."""
    out = []
    for s in range(0, hidden.shape[0], HEAD_CHUNK):
        logp = torch.log_softmax(lm_head(hidden[s:s + HEAD_CHUNK]).float(), -1)
        p = logp.exp()
        lp = logp.gather(-1, targets[s:s + HEAD_CHUNK, None])[:, 0]
        mu = (p * logp).sum(-1)
        sd = ((p * logp.square()).sum(-1) - mu.square()).clamp_min(0).sqrt()
        out.append(torch.stack([lp, mu, sd, -mu], -1))
    return torch.cat(out).cpu().numpy().astype(np.float16)


@torch.no_grad()
def score_ids(llm, ids, device="cuda"):
    """Plain causal LM over a token list with sliding windows. ids[0] is context (EOT of the previous document)."""
    ids_t = torch.tensor(ids, device=device)
    res, start, done = [], 0, 1  # `done`: index of the first target token not yet scored
    while done < len(ids):
        end = min(start + WINDOW, len(ids))
        h = llm.model(input_ids=ids_t[None, start:end]).last_hidden_state[0]
        first = done - start  # target position inside the window
        res.append(token_stats(llm.lm_head, h[first - 1:end - start - 1], ids_t[done:end]))
        done = end
        start = end - (WINDOW - STRIDE) if end < len(ids) else end
    return np.concatenate(res)


def text_ids(tok, text):
    """Training format of S1 (text_example: text.strip() + EOT), preceded by EOT as in a packed chunk."""
    eot = tok.convert_tokens_to_ids(openbumas.EOT)
    return [eot] + tok(text.strip() + openbumas.EOT, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def score_caption(model, caption, pixel_values, device="cuda"):
    """S3 format (caption_example): image block, caption + EOT; stats on the caption tokens only."""
    ids, labels = openbumas.caption_example(model.tok, caption, max_len=10_000)
    ids_t = torch.tensor(ids, device=device)[None]
    emb = model.llm.get_input_embeddings()(ids_t)
    img = model.encode_images(pixel_values.to(device)).to(emb.dtype).reshape(-1, emb.shape[-1])
    emb = emb.masked_scatter((ids_t == model.image_pad_id).unsqueeze(-1), img)
    h = model.llm.model(inputs_embeds=emb).last_hidden_state[0]
    lab = torch.tensor(labels, device=device)
    pos = (lab[1:] != -100).nonzero()[:, 0]
    return token_stats(model.llm.lm_head, h[pos], lab[1:][pos])
