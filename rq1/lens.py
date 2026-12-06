"""Model loading and the logit lens, for any of the RQ1 models (rq1.MODELS).

The models load in bf16 on a GPU with at least MIN_GPU_GB, or not at all:
4-bit loading damaged Gemma's predictions and 8-bit was very slow, so there is
no quantized path. torch and transformers are imported inside the functions,
so the analysis can import this package on a machine without them.

The logit lens reads layer l as softmax(softcap(lm_head(final_norm(h_l)))).
hidden_states holds the embeddings plus one entry per layer, and its last
entry already has the final norm applied, so the norm is skipped there.
check_lens() confirms this on every model: the lens on the last entry must
reproduce the model's own logits.
"""

from rq1 import MIN_GPU_GB, MODELS

# Where models keep their final norm. Gemma 4: model.language_model.norm (not
# per_layer_projection_norm). Qwen2.5: model.norm.
NORM_CANDIDATES = ("model.language_model.norm", "model.norm", "language_model.model.norm",
                   "model.text_model.norm")


def gpu_status(min_gb=MIN_GPU_GB):
    """(ok, total GB, message): whether a CUDA GPU with min_gb or more is present."""
    try:
        import torch
    except ImportError:
        return False, 0.0, "torch is not installed: analysis-only mode."
    if not torch.cuda.is_available():
        return False, 0.0, ("No CUDA GPU found: analysis-only mode. The experiment models run "
                            f"only in bf16 on a GPU with {min_gb}+ GB (never 4/8-bit).")
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    name = torch.cuda.get_device_name(0)
    if gb < min_gb:
        return False, gb, (f"{name} has {gb:.0f} GB, below the {min_gb} GB the models need in bf16. "
                           "Not loading them at reduced precision (it damages Gemma): analysis-only mode.")
    return True, gb, f"{name} ({gb:.0f} GB): models can load in bf16."


def load_model(key, cache_dir=None, min_gb=MIN_GPU_GB):
    """(model, tokenizer) for rq1.MODELS[key], in bf16 on the GPU. Refuses smaller GPUs."""
    ok, _, message = gpu_status(min_gb)
    if not ok:
        raise RuntimeError(message)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODELS[key]
    kwargs = {"revision": spec["revision"], "cache_dir": cache_dir}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **kwargs)
    try:
        model = AutoModelForCausalLM.from_pretrained(spec["id"], dtype=torch.bfloat16, device_map="cuda", **kwargs)
    except Exception as e:   # Gemma 4 may only load through its multimodal class
        print("Text-only class failed:", type(e).__name__, e)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(spec["id"], dtype=torch.bfloat16,
                                                            device_map="cuda", **kwargs)
    model.eval()
    if getattr(model.config, "quantization_config", None) or getattr(model, "is_quantized", False):
        raise RuntimeError("The model loaded quantized; RQ1 uses bf16 only")
    if next(model.parameters()).dtype != torch.bfloat16:
        raise RuntimeError("The model did not load in bf16")
    return model, tokenizer


def lens_parts(model):
    """The final norm, output layer and soft-capping of a model, checked against its config."""
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    hidden = config.hidden_size
    for name in NORM_CANDIDATES:
        try:
            norm = model.get_submodule(name)
        except AttributeError:
            continue
        break
    else:
        raise RuntimeError(f"No final norm found among {NORM_CANDIDATES}")
    assert norm.weight.shape[0] == hidden, f"{name} has size {norm.weight.shape[0]}, hidden size is {hidden}"
    lm_head = model.get_output_embeddings()
    assert lm_head.weight.shape[1] == hidden, "the output layer does not match the hidden size"
    return {"norm": norm, "norm_name": name, "lm_head": lm_head,
            "softcap": getattr(config, "final_logit_softcapping", None),
            "n_layers": config.num_hidden_layers, "hidden_size": hidden, "vocab": lm_head.weight.shape[0]}


def logits_from(parts, h, normalize=True):
    """Vocabulary logits (float32) for hidden states h, as the model's head computes them."""
    import torch

    if normalize:
        h = parts["norm"](h)
    logits = parts["lm_head"](h.to(parts["lm_head"].weight.dtype)).float()
    if parts["softcap"]:
        logits = parts["softcap"] * torch.tanh(logits / parts["softcap"])
    return logits


def hidden_states(model, tokenizer, text):
    """All hidden states for a text: a tuple of (1, tokens, hidden), embeddings first."""
    import torch

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        return model(**inputs, output_hidden_states=True).hidden_states


def check_lens(model, tokenizer, parts, text="The capital of France is"):
    """Assert the lens on the last hidden state reproduces the model's logits; return the gap."""
    import torch

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
        states = out.hidden_states
        assert len(states) == parts["n_layers"] + 1, f"{len(states)} hidden states for {parts['n_layers']} layers"
        lens = logits_from(parts, states[-1][0, -1], normalize=False)
        own = out.logits[0, -1].float()
    gap = float((lens - own).abs().max())
    assert int(lens.argmax()) == int(own.argmax()) and gap < 0.5, f"lens and model disagree (max gap {gap:.3f})"
    return gap


def layer_probs(model, tokenizer, parts, prompt):
    """Next-token probabilities at the last position, read at every layer: (layers + 1, vocab)."""
    import torch

    states = hidden_states(model, tokenizer, prompt)
    last = len(states) - 1
    with torch.no_grad():
        return torch.stack([torch.softmax(logits_from(parts, h[0, -1], normalize=i < last), dim=-1)
                            for i, h in enumerate(states)])


def track(probs, ind_tok, eng_toks):
    """Per layer: Indonesian and English probability, and each one's rank (1 = top).

    p_eng sums the first tokens of all English senses; rank_eng is the best
    rank of any of them.
    """
    p_ind = probs[:, ind_tok]
    eng = probs[:, eng_toks]
    p_best = eng.max(dim=-1).values
    return {"p_ind": p_ind.cpu().numpy(), "p_eng": eng.sum(dim=-1).cpu().numpy(),
            "rank_ind": ((probs > p_ind[:, None]).sum(dim=-1) + 1).cpu().numpy(),
            "rank_eng": ((probs > p_best[:, None]).sum(dim=-1) + 1).cpu().numpy(),
            "top": int(probs[-1].argmax())}


def word_states(model, tokenizer, word):
    """A word's state at every layer: the last token of 'Word: "<word>', (layers + 1, hidden)."""
    import torch

    return torch.stack([h[0, -1].float() for h in hidden_states(model, tokenizer, f'Word: "{word}')])


def cosine(a, b):
    """Cosine similarity per layer of two (layers + 1, hidden) tensors, as NumPy."""
    import torch

    return torch.nn.functional.cosine_similarity(a, b, dim=-1).cpu().numpy()


def generate(model, tokenizer, prompt, n=6):
    """Greedy continuation, for the sanity checks."""
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=n, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:])


def top_tokens(model, tokenizer, prompt, k=5):
    """The model's own top-k next tokens (no lens)."""
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        return model(**inputs).logits[0, -1].float().topk(k).indices.tolist()


# --- optional: a learned lens --------------------------------------------------------

def ridge_accumulate(model, tokenizer, parts, texts):
    """Sums X'X and X'Y per layer, mapping each layer's states (plus a bias) to the last layer's.

    Skips the first position of each text (the BOS token, whose states are
    outliers). Accumulates in float64 on the GPU, so no states are stored.
    """
    import torch

    d, n_layers = parts["hidden_size"], parts["n_layers"]
    xtx = torch.zeros(n_layers, d + 1, d + 1, dtype=torch.float64, device=model.device)
    xty = torch.zeros(n_layers, d + 1, d, dtype=torch.float64, device=model.device)
    tokens = 0
    for text in texts:
        states = hidden_states(model, tokenizer, text)
        y = states[-1][0, 1:].double()
        ones = torch.ones(len(y), 1, dtype=torch.float64, device=model.device)
        for layer in range(n_layers):
            x = torch.cat([states[layer][0, 1:].double(), ones], dim=1)
            xtx[layer] += x.T @ x
            xty[layer] += x.T @ y
        tokens += len(y)
    return xtx, xty, tokens


def ridge_solve(xtx, xty, alpha):
    """One (hidden + 1, hidden) float32 map per layer; the penalty is alpha times the mean variance."""
    import torch

    maps = []
    for a, b in zip(xtx, xty):
        d = a.shape[0] - 1
        penalty = torch.zeros_like(a)
        penalty[:d, :d] = torch.eye(d, dtype=a.dtype, device=a.device) * alpha * torch.trace(a[:d, :d]) / d
        maps.append(torch.linalg.solve(a + penalty, b).float())
    return maps


def learned_logits(parts, maps, h, layer):
    """Logits of layer `layer` (below the last) through its learned map."""
    import torch

    x = torch.cat([h.float(), torch.ones(*h.shape[:-1], 1, device=h.device)], dim=-1)
    return logits_from(parts, x @ maps[layer], normalize=False)


def learned_layer_probs(model, tokenizer, parts, maps, prompt):
    """Like layer_probs, with each layer read through its learned map."""
    import torch

    states = hidden_states(model, tokenizer, prompt)
    last = len(states) - 1
    with torch.no_grad():
        rows = [learned_logits(parts, maps, h[0, -1], i) if i < last
                else logits_from(parts, h[0, -1], normalize=False) for i, h in enumerate(states)]
        return torch.softmax(torch.stack(rows), dim=-1)


def lens_agreement(model, tokenizer, parts, maps, texts):
    """Per layer, how often each lens's top token matches the model's final top token (held-out texts)."""
    import torch

    n_layers = parts["n_layers"]
    hits = {"logit": torch.zeros(n_layers + 1), "learned": torch.zeros(n_layers + 1)}
    total = 0
    for text in texts:
        states = hidden_states(model, tokenizer, text)
        with torch.no_grad():
            final = logits_from(parts, states[-1][0, 1:], normalize=False).argmax(-1)
            for layer, h in enumerate(states):
                h = h[0, 1:]
                if layer == n_layers:
                    hits["logit"][layer] += len(final)
                    hits["learned"][layer] += len(final)
                    continue
                hits["logit"][layer] += (logits_from(parts, h).argmax(-1) == final).sum().item()
                hits["learned"][layer] += (learned_logits(parts, maps, h, layer).argmax(-1) == final).sum().item()
        total += len(final)
    return [{"layer": layer, "logit_lens_agreement": float(hits["logit"][layer] / total),
             "learned_lens_agreement": float(hits["learned"][layer] / total), "tokens": total}
            for layer in range(n_layers + 1)]
