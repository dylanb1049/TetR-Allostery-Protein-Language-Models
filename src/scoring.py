"""Model-facing helpers: ESM2 zero-shot scores, ESM2 attention, ProteinMPNN conditional probabilities.

Heavy imports (torch, transformers) happen inside the functions so that
`tetr_utils` and the analysis notebook work on a machine without a GPU.
All log-probability matrices are (L, 20) with columns in `AA` order.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"  # ProteinMPNN output column order (21 tokens)


# ---------------------------------------------------------------- ESM2 ----
def _load_esm(model_name: str, device: str | None = None, eager_attention: bool = False):
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = {"attn_implementation": "eager"} if eager_attention else {}
    model = EsmForMaskedLM.from_pretrained(model_name, **kw).to(device).eval()
    return tok, model, device


def esm2_logp(seq: str, model_name: str = "facebook/esm2_t33_650M_UR50D",
              device: str | None = None, batch_size: int = 16) -> np.ndarray:
    """Masked-marginal log-probabilities: mask one position at a time and read the
    distribution over the 20 amino acids.  LLR(mut) = logp[mut] - logp[wt]."""
    import torch

    tok, model, device = _load_esm(model_name, device)
    aa_ids = tok.convert_tokens_to_ids(list(AA))
    ids = tok(seq, return_tensors="pt")["input_ids"][0]  # <cls> residues <eos>
    L = len(seq)
    assert len(ids) == L + 2, "unexpected tokenisation"
    out = np.zeros((L, 20), dtype=np.float32)
    for start in range(0, L, batch_size):
        chunk = list(range(start, min(start + batch_size, L)))
        batch = ids.unsqueeze(0).repeat(len(chunk), 1)
        for k, p in enumerate(chunk):
            batch[k, p + 1] = tok.mask_token_id  # +1 because of <cls>
        batch = batch.to(device)
        with torch.no_grad():
            logits = model(input_ids=batch, attention_mask=torch.ones_like(batch)).logits
        lp = torch.log_softmax(logits.float(), dim=-1)
        for k, p in enumerate(chunk):
            out[p] = lp[k, p + 1, aa_ids].cpu().numpy()
    return out


def esm2_attention_scores(seq: str, model_name: str = "facebook/esm2_t33_650M_UR50D",
                          device: str | None = None, min_sep: int = 10, layers=None):
    """Self-attention of the *unmasked* wild-type sequence.

    Returns (A, received, received_long_range):
      A                    (L, L) attention averaged over heads (and `layers`, default all)
      received             mean attention each residue receives from all others
      received_long_range  same, but only counting queries >= min_sep residues away in sequence
    """
    import torch

    tok, model, device = _load_esm(model_name, device, eager_attention=True)
    enc = tok(seq, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    att = torch.stack(out.attentions)[:, 0]          # (layers, heads, T, T)
    att = att[:, :, 1:-1, 1:-1]                      # drop <cls>/<eos>
    if layers is not None:
        att = att[layers]
    A = att.float().mean(dim=(0, 1)).cpu().numpy()   # rows = query, cols = key
    L = A.shape[0]
    received = A.mean(0)
    sep = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    mask = sep >= min_sep
    long_range = (A * mask).sum(0) / np.maximum(mask.sum(0), 1)
    return A, received, long_range


# ---------------------------------------------------------- ProteinMPNN ----
def run_proteinmpnn_conditional(pdb_path, chain: str, mpnn_dir, out_dir, n_batches: int = 4, seed: int = 37):
    """Run ProteinMPNN's `--conditional_probs_only` mode: p(residue i | structure + all other residues).

    `chain` is the chain whose probabilities are wanted; 4AC0 supplies chain A only.  Needs the cloned repo:
        git clone https://github.com/dauparas/ProteinMPNN
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(Path(mpnn_dir) / "protein_mpnn_run.py"),
        "--pdb_path", str(pdb_path),
        "--pdb_path_chains", chain,
        "--out_folder", str(out_dir),
        "--conditional_probs_only", "1",
        "--num_seq_per_target", str(n_batches),
        "--batch_size", "1",
        "--seed", str(seed),
    ]
    subprocess.run(cmd, check=True)


def load_mpnn_logp(out_dir):
    """Parse ProteinMPNN's conditional-probability .npz.

    Returns (logp (L, 20) for the designed chain in AA order, native sequence string).
    Row i = i-th residue of the designed chain that has full backbone coordinates."""
    files = sorted((Path(out_dir) / "conditional_probs_only").glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz found under {out_dir}/conditional_probs_only")
    d = np.load(files[0])
    print("npz keys:", list(d.keys()), "| log_p shape:", d["log_p"].shape)
    lp = d["log_p"].mean(0)                         # average over the batches -> (L_total, 21)
    idx = np.where(d["design_mask"] > 0)[0]         # rows of the designed chain
    cols = [MPNN_ALPHABET.index(a) for a in AA]
    seq = "".join(MPNN_ALPHABET[int(i)] for i in d["S"][idx])
    return lp[idx][:, cols], seq
