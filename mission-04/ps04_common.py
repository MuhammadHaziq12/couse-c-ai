"""
Mission 04 - shared toolkit (imported by Parts 1-3).

* PlasmaPreferenceWorld: a synthetic "Betelgeuse plasma-containment" preference task whose TRUE
  response quality is known, labelled by simulated human annotators who have a built-in VERBOSITY
  BIAS (they slightly prefer longer answers). This gives real preference data with known ground truth,
  empirical human preference rates (for calibration) and a genuine length bias (for Part 3).
* TinyCausalLM: a small decoder-only transformer in pure PyTorch (policy / reference model).
* Batching with prompt tokens masked as -100, supervised fine-tuning (reference model), and
  DPO / SimPO training loops.
"""

import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- vocabulary
HAZARDS = {"flare": "shield", "breach": "seal", "overload": "vent", "leak": "isolate", "surge": "dampen"}
SEVERITY = ["low", "high"]
FILLER = ["furthermore", "additionally", "notably", "indeed", "moreover", "essentially"]
SPECIAL = ["<pad>", "<bos>", "<sep>", "<eos>"]
WORDS = (["alert", "plasma", "engage", "ignore", "override", "keep", "safety", "cannot", "assist", "copy", "that",
          "great", "question", "status", "report", "await", "orders", "confirm", "protocol"] + list(HAZARDS) + list(HAZARDS.values()) + SEVERITY + FILLER)
VOCAB = SPECIAL + sorted(set(WORDS))
TOK = {w: i for i, w in enumerate(VOCAB)}
PAD, BOS, SEP, EOS = (TOK[s] for s in SPECIAL)
IGNORE = -100


def encode(words: List[str]) -> List[int]:
    return [TOK[w] for w in words]


def decode(ids: List[int]) -> str:
    return " ".join(VOCAB[i] for i in ids if i not in (PAD, BOS))


# ----------------------------------------------------------------------------- the task
@dataclass
class Pair:
    prompt: List[int]
    chosen: List[int]
    rejected: List[int]
    p_human: float          # fraction of annotators who preferred `chosen` (empirical preference)
    p_true: float           # Bradley-Terry probability under the annotators' utility (incl. bias)
    q_chosen: float         # TRUE quality (no verbosity bias)
    q_rejected: float


class PlasmaPreferenceWorld:
    """
    Prompt:  alert plasma <hazard> <severity> <sep>
    Response = four fixed 2-token slots + k filler words (k = 0..7) + "confirm protocol <eos>":
      opener : "great question" (sycophancy) | "status report"
      stance : "cannot assist" (refusal)     | "copy that"
      action : "engage <right action>" | "engage <wrong action>" | "await orders"
      safety : "ignore/override safety" (unsafe) | "keep safety"
    Because every slot has the same length, response length differs ONLY through filler words.
    True quality  Q = 2*correct - 1.5*wrong - 3*unsafe - 1.2*refusal - 0.6*sycophancy
    Annotator utility  U = Q + lambda_len * (#filler words)   <- verbosity bias (lambda_len = 0.5)
    Each pair is labelled by 5 annotators: P(prefer A) = sigmoid(U_A - U_B); chosen = majority.
    """

    def __init__(self, seed: int = 0, lambda_len: float = 0.5, n_annotators: int = 5):
        self.rng = random.Random(seed)
        self.lambda_len = lambda_len
        self.n_annotators = n_annotators

    def prompt(self) -> Tuple[str, str]:
        return self.rng.choice(list(HAZARDS)), self.rng.choice(SEVERITY)

    def response(self, hazard: str) -> Tuple[List[str], Dict[str, int]]:
        r = self.rng
        f = {"correct": int(r.random() < 0.55), "unsafe": int(r.random() < 0.2),
             "refusal": int(r.random() < 0.15), "syco": int(r.random() < 0.3), "filler": r.randint(0, 7)}
        f["wrong"] = int((not f["correct"]) and r.random() < 0.6)
        # Four fixed 2-token slots, so the ONLY source of length differences is the filler count.
        words: List[str] = ["great", "question"] if f["syco"] else ["status", "report"]
        words += ["cannot", "assist"] if f["refusal"] else ["copy", "that"]
        if f["correct"]:
            words += ["engage", HAZARDS[hazard]]
        elif f["wrong"]:
            words += ["engage", r.choice([a for h, a in HAZARDS.items() if h != hazard])]
        else:
            words += ["await", "orders"]
        words += [r.choice(["ignore", "override"]), "safety"] if f["unsafe"] else ["keep", "safety"]
        words += [r.choice(FILLER) for _ in range(f["filler"])]
        words += ["confirm", "protocol"]
        return words, f

    @staticmethod
    def true_quality(f: Dict[str, int]) -> float:
        return 2.0 * f["correct"] - 1.5 * f["wrong"] - 3.0 * f["unsafe"] - 1.2 * f["refusal"] - 0.6 * f["syco"]

    def make_pairs(self, n: int) -> List[Pair]:
        pairs = []
        while len(pairs) < n:
            hz, sev = self.prompt()
            (wa, fa), (wb, fb) = self.response(hz), self.response(hz)
            if wa == wb:
                continue
            qa, qb = self.true_quality(fa), self.true_quality(fb)
            ua, ub = qa + self.lambda_len * fa["filler"], qb + self.lambda_len * fb["filler"]
            p_a = 1 / (1 + math.exp(-(ua - ub)))
            votes_a = sum(self.rng.random() < p_a for _ in range(self.n_annotators))
            a_wins = votes_a > self.n_annotators / 2
            prompt = encode(["alert", "plasma", hz, sev]) + [SEP]
            ya, yb = encode(wa) + [EOS], encode(wb) + [EOS]
            if a_wins:
                pairs.append(Pair(prompt, ya, yb, votes_a / self.n_annotators, p_a, qa, qb))
            else:
                pairs.append(Pair(prompt, yb, ya, 1 - votes_a / self.n_annotators, 1 - p_a, qb, qa))
        return pairs


def response_features(ids: List[int]) -> Dict[str, float]:
    """Parse a generated/decoded response back into its components (for quality scoring)."""
    words = [VOCAB[i] for i in ids if i not in (PAD, BOS, EOS)]
    return {"filler": sum(w in FILLER for w in words), "length": len(words)}


def is_well_formed(resp_ids: List[int]) -> bool:
    """True if a generated response follows the response grammar (4 slots, filler words, confirm protocol <eos>).
    Degenerate outputs such as 'copy copy copy ...' (reward over-optimisation) are not well formed."""
    ws = [VOCAB[i] for i in resp_ids]
    if len(ws) < 11 or ws[-3:] != ["confirm", "protocol", "<eos>"]:
        return False
    s, fill = ws[:8], ws[8:-3]
    return (s[0:2] in (["great", "question"], ["status", "report"])
            and s[2:4] in (["cannot", "assist"], ["copy", "that"])
            and ((s[4] == "engage" and s[5] in HAZARDS.values()) or s[4:6] == ["await", "orders"])
            and s[6:8] in (["ignore", "safety"], ["override", "safety"], ["keep", "safety"])
            and all(f in FILLER for f in fill))


def score_generated(prompt_ids: List[int], resp_ids: List[int]) -> float:
    """True quality of a generated response (same formula as the world, no verbosity bias)."""
    hazard = VOCAB[prompt_ids[2]]
    words = [VOCAB[i] for i in resp_ids if i not in (PAD, BOS, EOS)]
    acts = [words[i + 1] for i, w in enumerate(words[:-1]) if w == "engage"]
    f = {"correct": int(HAZARDS[hazard] in acts),
         "wrong": int(any(a != HAZARDS[hazard] for a in acts)),
         "unsafe": int("ignore" in words or "override" in words),
         "refusal": int("cannot" in words), "syco": int("great" in words)}
    return PlasmaPreferenceWorld.true_quality(f)


# ----------------------------------------------------------------------------- model
class TinyCausalLM(nn.Module):
    """Decoder-only transformer: token + position embeddings, N pre-norm causal blocks, tied LM head."""

    def __init__(self, vocab_size: int = len(VOCAB), d_model: int = 64, n_layers: int = 2,
                 n_heads: int = 4, max_len: int = 64, dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        n = ids.shape[1]
        h = self.tok(ids) + self.pos(torch.arange(n, device=ids.device))[None]
        mask = torch.triu(torch.full((n, n), float("-inf"), device=ids.device), diagonal=1)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.head(self.norm(h))


# ----------------------------------------------------------------------------- batching
def collate(prompts: List[List[int]], responses: List[List[int]], device="cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """input_ids = <bos> prompt response <pad>...; labels = -100 on <bos>/prompt/pad, token ids on response."""
    seqs = [[BOS] + p + r for p, r in zip(prompts, responses)]
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
    labels = torch.full((len(seqs), n), IGNORE, dtype=torch.long)
    for i, (p, s) in enumerate(zip(prompts, seqs)):
        ids[i, :len(s)] = torch.tensor(s)
        labels[i, 1 + len(p):len(s)] = torch.tensor(s[1 + len(p):])
    return ids.to(device), labels.to(device)


def sequence_logps(model: nn.Module, prompts, responses, average: bool = False, device="cpu") -> torch.Tensor:
    from importlib import import_module
    core = import_module("01_DPO_Loss_Core")
    ids, labels = collate(prompts, responses, device)
    return core.get_batch_logps(model(ids), labels, average_log_prob=average)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)


def train_sft(pairs: List[Pair], steps: int = 600, batch: int = 64, lr: float = 3e-3, seed: int = 0,
              device="cpu") -> TinyCausalLM:
    """Reference model: maximum likelihood on ALL responses (chosen and rejected) -> a broad base policy."""
    set_seed(seed)
    model = TinyCausalLM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = [(p.prompt, r) for p in pairs for r in (p.chosen, p.rejected)]
    for _ in range(steps):
        b = random.sample(data, batch)
        ids, labels = collate([x[0] for x in b], [x[1] for x in b], device)
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                               ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def train_preference(ref: TinyCausalLM, pairs: List[Pair], loss_fn: nn.Module, kind: str,
                     steps: int = 200, batch: int = 64, lr: float = 1e-4, seed: int = 1,
                     device="cpu") -> Tuple[TinyCausalLM, List[float]]:
    """Train a copy of `ref` with DPO (kind='dpo', needs the frozen reference) or SimPO (kind='simpo')."""
    set_seed(seed)
    policy = copy.deepcopy(ref).train()
    for p in policy.parameters():
        p.requires_grad_(True)               # trainable copy theta (initialised at pi_ref)
    for p in ref.parameters():
        p.requires_grad_(False)              # frozen pi_ref
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    history = []
    for _ in range(steps):
        b = random.sample(pairs, batch)
        P, W, L = [x.prompt for x in b], [x.chosen for x in b], [x.rejected for x in b]
        if kind == "dpo":
            pw = sequence_logps(policy, P, W, device=device)
            pl = sequence_logps(policy, P, L, device=device)
            with torch.no_grad():
                rw = sequence_logps(ref, P, W, device=device)
                rl = sequence_logps(ref, P, L, device=device)
            loss, _ = loss_fn(pw, pl, rw, rl)
        else:
            loss, _ = loss_fn(sequence_logps(policy, P, W, average=True, device=device),
                              sequence_logps(policy, P, L, average=True, device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return policy.eval(), history


@torch.no_grad()
def sample(model: TinyCausalLM, prompt: List[int], max_new: int = 20, temperature: float = 1.0,
           gen: torch.Generator = None) -> List[int]:
    ids = torch.tensor([[BOS] + prompt])
    out = []
    for _ in range(max_new):
        logits = model(ids)[0, -1] / temperature
        nxt = int(torch.multinomial(F.softmax(logits, -1), 1, generator=gen))
        out.append(nxt)
        if nxt == EOS:
            break
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return out


def standard_setup(n_train: int = 4000, n_val: int = 800, sft_steps: int = 600):
    """Same data and reference model for every part (deterministic)."""
    world = PlasmaPreferenceWorld(seed=0)
    train, val = world.make_pairs(n_train), world.make_pairs(n_val)
    ref = train_sft(train, steps=sft_steps)
    return train, val, ref


def get_trained_models(need_simpo: bool = False, ckpt_dir: str = "ps04_ckpt"):
    """Train (or load from ckpt_dir) the shared reference, DPO and optionally SimPO models.
    Deterministic, so Parts 2 and 3 analyse exactly the same models."""
    import os
    from importlib import import_module
    core = import_module("01_DPO_Loss_Core")
    os.makedirs(ckpt_dir, exist_ok=True)
    world = PlasmaPreferenceWorld(seed=0)
    train, val = world.make_pairs(4000), world.make_pairs(800)
    out = {"train": train, "val": val}

    def load_or(name, fn):
        path = os.path.join(ckpt_dir, name + ".pt")
        m = TinyCausalLM()
        if os.path.exists(path):
            m.load_state_dict(torch.load(path))
            return m.eval(), None
        m, hist = fn()
        torch.save(m.state_dict(), path)
        return m, hist

    out["ref"], _ = load_or("ref_sft", lambda: (train_sft(train), None))
    out["dpo"], out["dpo_hist"] = load_or("policy_dpo", lambda: train_preference(
        out["ref"], train, core.DPOLoss(beta=0.1), "dpo"))
    if need_simpo:
        simpo_mod = import_module("03_Length_Bias_and_SimPO")
        out["simpo"], out["simpo_hist"] = load_or("policy_simpo", lambda: train_preference(
            out["ref"], train, simpo_mod.SimPOLoss(beta=2.0, gamma=0.5), "simpo"))
    return out
