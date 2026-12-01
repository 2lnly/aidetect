"""PairScorer: the per-chunk model passes (REBUILD.md §5.4, FACTS §1.5).

One forward pass each of the observer O (Qwen3-0.6B) and the performer P (Qwen3-1.7B). The chunk's tokens are
preceded by `<|endoftext|>` (Qwen3 has no BOS token), so every chunk token is predicted. For each token t:

- `lp[m]`, `rank[m]`: log-probability and rank (1 = top) of the observed token under model m;
- `mu[AB]`, `s2[AB]`: mu_AB = sum_v A(v) log B(v) and s2_AB = sum_v A(v) (log B(v))^2 for every (sampling A,
  scoring B) pair, A, B in {O, P}. Both models share one tokenizer and vocabulary, which the sums need;
- `samp[AB]`: log B of `n_samples` (32) tokens drawn from A's distribution at that position (decision
  002: sampling-based Fast-DetectGPT reading), by inverse-CDF sampling with uniforms from a CPU generator seeded by
  the chunk's crc32, so a chunk gets the same draws whatever the batch it is scored in;
- `hid[key]`: mean-pooled hidden states (over the chunk's tokens) of 4 layers per model, keys like "O7", "P28";
- `lp_asst`, `rank_asst`: the observer's log-probabilities and ranks of the same tokens when the text is framed as
  its own chat reply (assistant context), for the `aux` features;
- `offsets`: character offsets of each token in the chunk, for the sentence window model.

Device and dtype are fixed per bundle: features for training and for inference must come from the same model
files, dtype and device (REBUILD.md §4.3). The default is CUDA when available, float32 with TF32 off.
"""
import json
import os
import zlib

import numpy as np

PAIRS = ("OO", "OP", "PO", "PP")
N_SAMPLES = 32
ASSISTANT_PROMPT = "Write a text."
DOC_PREFIX_TOKEN = "<|endoftext|>"


def default_layers(n_layers):
    """Four hidden layers spread through the network: about 1/4, 1/2 and 3/4 of the depth, and the last one
    (hidden_states index; 0 is the embedding output)."""
    return sorted({round(n_layers / 4), round(n_layers / 2), round(3 * n_layers / 4), n_layers})


def model_revision(model_dir):
    """The pinned revision of a model directory, from data/raw/_provenance.tsv when listed there."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prov = os.path.join(root, "data", "raw", "_provenance.tsv")
    name = os.path.basename(os.path.normpath(model_dir))
    if os.path.exists(prov):
        for line in open(prov, encoding="utf-8"):
            cols = line.rstrip("\n").split("\t")
            if len(cols) > 2 and os.path.basename(cols[0]) == name:
                return cols[2]
    return None


def token_stats(logits, ids, n_samples=N_SAMPLES, generator=None):
    """Per-token statistics from next-token logits.

    logits: {"O": [n, V], "P": [n, V]} float tensors, row t predicting ids[t]; ids: [n] long tensor.
    Returns numpy arrays: lp[m], rank[m] (n,), mu[AB], s2[AB] (n,), samp[AB] (n, n_samples)."""
    import torch
    logp = {m: torch.log_softmax(v.float(), dim=-1) for m, v in logits.items()}
    out = {"lp": {}, "rank": {}, "mu": {}, "s2": {}, "samp": {}}
    for m, lpm in logp.items():
        tok = lpm.gather(1, ids[:, None])[:, 0]
        out["lp"][m] = tok.cpu().numpy().astype(np.float32)
        out["rank"][m] = ((lpm > tok[:, None]).sum(1) + 1).cpu().numpy().astype(np.int32)
    for a, lpa in logp.items():
        pa = lpa.exp()
        draws = None
        if n_samples:
            # inverse-CDF sampling: uniforms from a CPU generator seeded by the chunk text, searched in a float64
            # cumulative distribution, so the draws do not depend on batch composition or GPU kernel choice
            u = torch.rand((pa.shape[0], n_samples), generator=generator, dtype=torch.float64).to(pa.device)
            cdf = torch.cumsum(pa.double(), dim=1)
            cdf = cdf / cdf[:, -1:]
            draws = torch.searchsorted(cdf, u).clamp_max(pa.shape[1] - 1)
        for b, lpb in logp.items():
            out["mu"][a + b] = (pa * lpb).sum(1).cpu().numpy().astype(np.float32)
            out["s2"][a + b] = (pa * lpb * lpb).sum(1).cpu().numpy().astype(np.float32)
            if draws is not None:
                out["samp"][a + b] = lpb.gather(1, draws).cpu().numpy().astype(np.float16)
    return out


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)


class PairScorer:
    def __init__(self, observer, performer, device=None, dtype="float32", max_tokens=256, n_samples=N_SAMPLES,
                 layers_O=None, layers_P=None, assistant=True, batch_size=8, **_ignored):
        import torch
        from transformers import AutoModelForCausalLM
        self.observer, self.performer = observer, performer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.max_tokens, self.n_samples, self.assistant, self.batch_size = max_tokens, n_samples, assistant, batch_size
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = load_tokenizer(observer)
        tok_p = load_tokenizer(performer)
        if self.tokenizer.get_vocab() != tok_p.get_vocab():
            raise ValueError("observer and performer must share one tokenizer (mu_AB sums over one vocabulary)")
        td = getattr(torch, dtype)
        self.models = {"O": AutoModelForCausalLM.from_pretrained(observer, dtype=td).to(self.device).eval(),
                       "P": AutoModelForCausalLM.from_pretrained(performer, dtype=td).to(self.device).eval()}
        vs = {m.config.vocab_size for m in self.models.values()}
        if len(vs) != 1:
            raise ValueError(f"vocabulary sizes differ: {vs}")
        self.layers = {"O": list(layers_O or default_layers(self.models["O"].config.num_hidden_layers)),
                       "P": list(layers_P or default_layers(self.models["P"].config.num_hidden_layers))}
        self.prefix_id = self.tokenizer.convert_tokens_to_ids(DOC_PREFIX_TOKEN)
        chat = self.tokenizer.apply_chat_template([{"role": "user", "content": ASSISTANT_PROMPT}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        self.asst_prefix = self.tokenizer(chat, add_special_tokens=False)["input_ids"]
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.prefix_id

    def config(self):
        """Everything a bundle needs to rebuild this scorer and to check that features match."""
        return {"observer": self.observer, "performer": self.performer,
                "observer_revision": model_revision(self.observer), "performer_revision": model_revision(self.performer),
                "device": self.device, "dtype": self.dtype, "max_tokens": self.max_tokens,
                "n_samples": self.n_samples, "layers_O": self.layers["O"], "layers_P": self.layers["P"],
                "assistant": self.assistant, "assistant_prompt": ASSISTANT_PROMPT, "doc_prefix": DOC_PREFIX_TOKEN}

    def config_key(self):
        """Short hash of the settings that change feature values."""
        c = {k: v for k, v in self.config().items() if k != "device"}
        c["device_type"] = self.device.split(":")[0]
        return format(zlib.crc32(json.dumps(c, sort_keys=True).encode()), "08x")

    def encode(self, text):
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        if len(ids) > self.max_tokens:
            raise ValueError(f"chunk has {len(ids)} tokens > max_tokens {self.max_tokens}; cut it with chunk_text")
        return ids, np.asarray(offs, dtype=np.int32).reshape(-1, 2)

    def _forward(self, model, seqs, hidden):
        """Batched forward pass of right-padded sequences; returns (logits list, hidden_states or None)."""
        import torch
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        out = model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                    output_hidden_states=hidden, use_cache=False)
        return out.logits, (out.hidden_states if hidden else None)

    def score(self, texts):
        """One record per chunk text (see the module docstring)."""
        import torch
        enc = [self.encode(t) for t in texts]
        recs = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: -len(enc[i][0]))
        with torch.inference_mode():
            for b0 in range(0, len(order), self.batch_size):
                idx = [i for i in order[b0:b0 + self.batch_size] if len(enc[i][0]) > 0]
                for i in order[b0:b0 + self.batch_size]:
                    if len(enc[i][0]) == 0:
                        raise ValueError("empty chunk")
                seqs = [[self.prefix_id] + enc[i][0] for i in idx]
                res = {}
                for m in ("O", "P"):
                    res[m] = self._forward(self.models[m], seqs, hidden=True)
                if self.assistant:
                    aseqs = [self.asst_prefix + enc[i][0] for i in idx]
                    alog, _ = self._forward(self.models["O"], aseqs, hidden=False)
                k0 = len(self.asst_prefix)
                for j, i in enumerate(idx):
                    ids, offs = enc[i]
                    n = len(ids)
                    tid = torch.tensor(ids, device=self.device)
                    gen = torch.Generator().manual_seed(zlib.crc32(texts[i].encode("utf-8")))  # CPU generator
                    st = token_stats({m: res[m][0][j, :n] for m in ("O", "P")}, tid, self.n_samples, gen)
                    hid = {}
                    for m in ("O", "P"):
                        hs = res[m][1]
                        for layer in self.layers[m]:
                            hid[f"{m}{layer}"] = hs[layer][j, 1:n + 1].float().mean(0).cpu().numpy().astype(np.float16)
                    rec = {"n": n, "ids": np.asarray(ids, dtype=np.int32), "offsets": offs, **st, "hid": hid}
                    if self.assistant:
                        lpa = torch.log_softmax(alog[j, k0 - 1:k0 - 1 + n].float(), dim=-1)
                        tok = lpa.gather(1, tid[:, None])[:, 0]
                        rec["lp_asst"] = tok.cpu().numpy().astype(np.float32)
                        rec["rank_asst"] = ((lpa > tok[:, None]).sum(1) + 1).cpu().numpy().astype(np.int32)
                    recs[i] = rec
                del res
                if self.assistant:
                    del alog
        return recs
