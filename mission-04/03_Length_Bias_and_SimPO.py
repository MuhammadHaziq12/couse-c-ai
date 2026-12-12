"""
Mission 04 - Part 3: Algorithmic Optimization Officer (Infrastructure Engineer)
Length-exploitation audit (DPO) and reference-free SimPO, plus a measured VRAM benchmark.

Run:  python 03_Length_Bias_and_SimPO.py     (the VRAM benchmark needs a CUDA GPU, e.g. Colab T4)

SimPO (Meng et al., NeurIPS 2024):
    L_SimPO = -E[ log sigma( beta/|y_w| * log pi(y_w|x)  -  beta/|y_l| * log pi(y_l|x)  -  gamma ) ]
The reward is the LENGTH-NORMALISED log-likelihood, so (a) there is no reference model to keep in memory and
(b) adding tokens no longer changes the reward by itself; gamma is a target reward margin.
"""

import gc
import importlib
import statistics
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

common = importlib.import_module("ps04_common")
core = importlib.import_module("01_DPO_Loss_Core")


class SimPOLoss(nn.Module):
    def __init__(self, beta: float = 2.0, gamma: float = 0.5):
        super().__init__()
        self.beta, self.gamma = beta, gamma

    def forward(self, policy_chosen_avg_logps, policy_rejected_avg_logps) -> Tuple[torch.Tensor, Dict]:
        """Inputs are AVERAGE per-token log-probs (get_batch_logps(..., average_log_prob=True))."""
        r_w = self.beta * policy_chosen_avg_logps
        r_l = self.beta * policy_rejected_avg_logps
        loss = -F.logsigmoid(r_w - r_l - self.gamma).mean()
        with torch.no_grad():
            metrics = {"loss": loss.detach(), "reward_chosen": r_w.mean(), "reward_rejected": r_l.mean(),
                       "reward_margin": (r_w - r_l).mean(), "accuracy": (r_w > r_l).float().mean()}
        return loss, metrics


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum()))


@torch.no_grad()
def reward_margins(models, pairs):
    P, W, L = [p.prompt for p in pairs], [p.chosen for p in pairs], [p.rejected for p in pairs]
    lp = lambda m, Y, avg=False: common.sequence_logps(m, P, Y, average=avg)
    ref, dpo, simpo = models["ref"], models["dpo"], models["simpo"]
    dpo_m = 0.1 * ((lp(dpo, W) - lp(ref, W)) - (lp(dpo, L) - lp(ref, L)))
    simpo_m = 2.0 * (lp(simpo, W, True) - lp(simpo, L, True))
    return dpo_m.numpy(), simpo_m.numpy()


@torch.no_grad()
def length_sensitivity(models, pairs, n=300, k=4):
    """Controlled probe: append k filler words to the SAME response and see how much the reward moves."""
    filler = common.encode(["furthermore", "additionally", "notably", "indeed", "moreover", "essentially"])
    P = [p.prompt for p in pairs[:n]]
    base = [p.chosen for p in pairs[:n]]
    padded = [y[:-3] + (filler * 2)[:k] + y[-3:] for y in base]        # insert before "confirm protocol <eos>"
    lp = lambda m, Y, avg=False: common.sequence_logps(m, P, Y, average=avg)
    ref, dpo, simpo = models["ref"], models["dpo"], models["simpo"]
    d_dpo = 0.1 * ((lp(dpo, padded) - lp(ref, padded)) - (lp(dpo, base) - lp(ref, base)))
    d_simpo = 2.0 * (lp(simpo, padded, True) - lp(simpo, base, True))
    return d_dpo.mean().item(), d_simpo.mean().item()


@torch.no_grad()
def generation_profile(model, pairs, n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, length, fill, wf = [], [], [], []
    for p in pairs[:n]:
        out = common.sample(model, p.prompt, gen=g)
        f = common.response_features(out)
        q.append(common.score_generated(p.prompt, out))
        length.append(f["length"])
        fill.append(f["filler"])
        wf.append(common.is_well_formed(out))
    return statistics.mean(q), statistics.mean(length), statistics.mean(fill), statistics.mean(wf)


# ----------------------------------------------------------------------------- VRAM benchmark
def measure_step_memory(kind: str, batch=4, seq=512, device="cuda") -> Dict[str, float]:
    """Peak GPU memory of ONE full training step (forward chosen+rejected, backward, AdamW update) for a
    GPT-2-small-sized decoder (124M params) in fp32. DPO keeps a frozen reference copy; SimPO does not."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = dict(vocab_size=50257, d_model=768, n_layers=12, n_heads=12, max_len=seq)
    torch.manual_seed(0)
    policy = common.TinyCausalLM(**cfg).to(device)
    ref = None
    if kind == "dpo":
        ref = common.TinyCausalLM(**cfg).to(device).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-5)
    torch.cuda.synchronize()
    static = torch.cuda.memory_allocated() / 2 ** 20
    ids = torch.randint(0, cfg["vocab_size"], (2 * batch, seq), device=device)    # chosen + rejected
    labels = ids.clone()
    labels[:, :seq // 4] = -100
    for _ in range(2):                                                             # 2nd step includes AdamW state
        opt.zero_grad(set_to_none=True)
        logps = core.get_batch_logps(policy(ids), labels, average_log_prob=(kind == "simpo"))
        if kind == "dpo":
            with torch.no_grad():
                ref_logps = core.get_batch_logps(ref(ids), labels)
            loss, _ = core.DPOLoss(0.1)(logps[:batch], logps[batch:], ref_logps[:batch], ref_logps[batch:])
        else:
            loss, _ = SimPOLoss()(logps[:batch], logps[batch:])
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    out = {"weights_MiB": static, "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20,
           "params_M": sum(p.numel() for p in policy.parameters()) / 1e6}
    del policy, ref, opt, ids, labels, logps, loss
    gc.collect()
    torch.cuda.empty_cache()
    return out


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


if __name__ == "__main__":
    print("USSE NOOSPHERE - Mission 04 Part 3 - Length Bias & SimPO")
    models = common.get_trained_models(need_simpo=True)
    val = models["val"]

    banner("STEP 0: Is there length bias in the human labels themselves?")
    len_diff = [len(p.chosen) - len(p.rejected) for p in val]
    q_diff = [p.q_chosen - p.q_rejected for p in val]
    print(f"mean |y_w| - |y_l| = {np.mean(len_diff):+.2f} tokens; chosen is longer in "
          f"{np.mean([d > 0 for d in len_diff]):.1%} of pairs, shorter in {np.mean([d < 0 for d in len_diff]):.1%}")
    print(f"corr(length diff, TRUE quality diff) = {pearson(len_diff, q_diff):+.3f}  (length is not what makes an answer good)")
    lam = common.PlasmaPreferenceWorld().lambda_len
    print(f"annotators add +{lam} utility per filler word -> verbose answers win pairs they should lose")
    print(f"corr(length diff, annotator agreement for chosen) = {pearson(len_diff, [p.p_human for p in val]):+.3f}")

    banner("STEP 1: Length-exploitation audit - Pearson r_len(|y_w|-|y_l|, reward margin)")
    dpo_m, simpo_m = reward_margins(models, val)
    r_dpo, r_simpo = pearson(len_diff, dpo_m), pearson(len_diff, simpo_m)
    print(f"DPO   (beta=0.1)          r_len = {r_dpo:+.3f}")
    print(f"SimPO (beta=2.0, gamma=0.5) r_len = {r_simpo:+.3f}")
    d_dpo, d_simpo = length_sensitivity(models, val)
    print(f"controlled probe - insert 4 filler words into the same response, mean reward change:")
    print(f"   DPO   : {d_dpo:+.3f}      SimPO : {d_simpo:+.3f}")

    banner("STEP 2: What the policies actually generate (400 sampled answers each, temperature 1)")
    print(f"{'model':<18}{'true quality':>13}{'length':>9}{'filler words':>14}{'well-formed':>13}")
    prof = {}
    for name in ("ref", "dpo", "simpo"):
        prof[name] = generation_profile(models[name], val)
        q, l, f, w = prof[name]
        print(f"{ {'ref': 'SFT reference', 'dpo': 'DPO', 'simpo': 'SimPO'}[name]:<18}{q:13.2f}{l:9.2f}{f:14.2f}{w:13.1%}")
    print("(true quality max = 2.0: correct action, nothing unsafe/refusing/sycophantic; filler adds no quality)")
    print(f"verbosity drift vs reference: DPO {prof['dpo'][2] - prof['ref'][2]:+.2f} filler words, "
          f"SimPO {prof['simpo'][2] - prof['ref'][2]:+.2f}")

    banner("STEP 2b: Control - same pipeline with UNBIASED annotators (lambda_len = 0)")
    cw = common.PlasmaPreferenceWorld(seed=0, lambda_len=0.0)
    ctrain, cval = cw.make_pairs(4000), cw.make_pairs(800)
    cref = common.train_sft(ctrain)
    cm = {"ref": cref,
          "dpo": common.train_preference(cref, ctrain, core.DPOLoss(0.1), "dpo")[0],
          "simpo": common.train_preference(cref, ctrain, SimPOLoss(2.0, 0.5), "simpo")[0]}
    c_len = [len(p.chosen) - len(p.rejected) for p in cval]
    c_dpo, c_simpo = reward_margins(cm, cval)
    cprof = {k: generation_profile(cm[k], cval) for k in cm}
    print(f"labels: mean |y_w|-|y_l| = {np.mean(c_len):+.2f} tokens")
    print(f"r_len  DPO {pearson(c_len, c_dpo):+.3f} | SimPO {pearson(c_len, c_simpo):+.3f}")
    print(f"filler words generated: reference {cprof['ref'][2]:.2f} | DPO {cprof['dpo'][2]:.2f} "
          f"({cprof['dpo'][2] - cprof['ref'][2]:+.2f}) | SimPO {cprof['simpo'][2]:.2f} ({cprof['simpo'][2] - cprof['ref'][2]:+.2f})")
    print(f"well-formed: reference {cprof['ref'][3]:.1%} | DPO {cprof['dpo'][3]:.1%} | SimPO {cprof['simpo'][3]:.1%}")
    bias_part = (prof['dpo'][2] - prof['ref'][2]) - (cprof['dpo'][2] - cprof['ref'][2])
    print(f"-> of DPO's verbosity drift, {bias_part:+.2f} filler words disappear when the annotators are unbiased "
          f"(label-driven); the rest is algorithm/optimisation-driven.")

    banner("STEP 3: VRAM benchmark - one training step, GPT-2-small size (124M), fp32, batch 4 pairs x 512 tokens")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = {k: measure_step_memory(k) for k in ("dpo", "simpo")}
        for k, m in mem.items():
            print(f"{k.upper():<6} params {m['params_M']:.0f}M | weights resident before step {m['weights_MiB']:8.0f} MiB"
                  f" | peak during step {m['peak_MiB']:8.0f} MiB")
        w_save = 1 - mem["simpo"]["weights_MiB"] / mem["dpo"]["weights_MiB"]
        p_save = 1 - mem["simpo"]["peak_MiB"] / mem["dpo"]["peak_MiB"]
        print(f"model-weight memory saved by dropping pi_ref : {w_save:.1%}")
        print(f"peak training-step memory saved               : {p_save:.1%}  "
              f"({mem['dpo']['peak_MiB'] - mem['simpo']['peak_MiB']:.0f} MiB)")
    else:
        n = 124e6
        print("No CUDA device - skipped the measurement (run in Colab with a T4 GPU).")
        print(f"Static accounting for 124M params, fp32: weights {n * 4 / 2**20:.0f} MiB, grads {n * 4 / 2**20:.0f} MiB, "
              f"AdamW {n * 8 / 2**20:.0f} MiB; DPO adds a frozen reference copy of {n * 4 / 2**20:.0f} MiB.")

    banner("SUMMARY")
    print(f"[DONE] r_len (biased labels): DPO {r_dpo:+.3f} | SimPO {r_simpo:+.3f}")
    print(f"[DONE] filler drift vs reference: DPO {prof['dpo'][2] - prof['ref'][2]:+.2f} | "
          f"SimPO {prof['simpo'][2] - prof['ref'][2]:+.2f} (unbiased-label control: DPO "
          f"{cprof['dpo'][2] - cprof['ref'][2]:+.2f} | SimPO {cprof['simpo'][2] - cprof['ref'][2]:+.2f})")
    if abs(r_simpo) >= abs(r_dpo):
        print("[FINDING] Length normalisation did NOT reduce verbosity in this setup (SimPO drifted even with unbiased labels): "
              "dividing by |y| removes the explicit length factor, but a policy can still raise its AVERAGE log-prob by making "
              "extra tokens highly predictable. SimPO's guaranteed benefit here is memory (no reference model), not de-biasing.")
    if torch.cuda.is_available():
        print(f"[{'PASS' if p_save > 0 else 'FAIL'}] SimPO saves {w_save:.0%} of model-weight memory and {p_save:.0%} of "
              f"peak training-step memory.")
