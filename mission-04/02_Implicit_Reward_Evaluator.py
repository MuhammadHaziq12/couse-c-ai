"""
Mission 04 - Part 2: Data Scientist (Diagnostics & Analysis)
Implicit reward evaluation & Bradley-Terry calibration audit.

Run:  python 02_Implicit_Reward_Evaluator.py      (needs ps04_common.py and 01_DPO_Loss_Core.py)

DPO never trains an explicit reward model, but the optimal policy defines one:
    r_hat(x, y) = beta * log( pi_theta(y|x) / pi_ref(y|x) )        (+ a prompt-only term that cancels in pairs)
Under the Bradley-Terry model  P(y_A > y_B | x) = sigma( r_hat(x, y_A) - r_hat(x, y_B) ).
We measure (1) pairwise accuracy of r_hat against the human (majority) labels and against the hidden TRUE quality,
(2) calibration of the BT probabilities against the EMPIRICAL fraction of the 5 annotators that agreed,
using a reliability diagram and the Expected Calibration Error (ECE).
Everything is computed from a real reference model and a real DPO-trained policy (no hard-coded log-probs).
"""

import importlib
import math
import random
from typing import Dict, List

import numpy as np
import torch

common = importlib.import_module("ps04_common")
BETA = 0.1


@torch.no_grad()
def implicit_rewards(policy, ref, prompts: List[List[int]], responses: List[List[int]], beta: float = BETA,
                     chunk: int = 256) -> torch.Tensor:
    """r_hat(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x)), one value per sequence."""
    out = []
    for i in range(0, len(prompts), chunk):
        P, Y = prompts[i:i + chunk], responses[i:i + chunk]
        out.append(beta * (common.sequence_logps(policy, P, Y) - common.sequence_logps(ref, P, Y)))
    return torch.cat(out)


def evaluate_implicit_rewards(policy, ref, pairs, beta: float = BETA) -> Dict[str, object]:
    P = [p.prompt for p in pairs]
    r_w = implicit_rewards(policy, ref, P, [p.chosen for p in pairs], beta)
    r_l = implicit_rewards(policy, ref, P, [p.rejected for p in pairs], beta)
    margin = r_w - r_l
    q_w = torch.tensor([p.q_chosen for p in pairs])
    q_l = torch.tensor([p.q_rejected for p in pairs])
    strict = q_w != q_l                                    # pairs where the TRUE quality differs
    true_better_is_chosen = (q_w > q_l)
    model_prefers_chosen = margin > 0
    return {
        "r_w": r_w, "r_l": r_l, "margin": margin,
        "acc_vs_human": model_prefers_chosen.float().mean().item(),
        "acc_vs_truth": (model_prefers_chosen[strict] == true_better_is_chosen[strict]).float().mean().item(),
        "human_vs_truth": true_better_is_chosen[strict].float().mean().item(),
        "n_strict": int(strict.sum()),
        "mean_r_w": r_w.mean().item(), "mean_r_l": r_l.mean().item(), "mean_margin": margin.mean().item(),
    }


def compute_calibration_curve(pred: np.ndarray, empirical: np.ndarray, n_bins: int = 10):
    """Bin the predicted probabilities; compare mean prediction with mean empirical preference per bin."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(pred, edges) - 1, 0, n_bins - 1)
    centers, mean_pred, mean_emp, counts = [], [], [], []
    for b in range(n_bins):
        m = idx == b
        centers.append((edges[b] + edges[b + 1]) / 2)
        counts.append(int(m.sum()))
        mean_pred.append(pred[m].mean() if m.any() else np.nan)
        mean_emp.append(empirical[m].mean() if m.any() else np.nan)
    counts = np.array(counts)
    gaps = np.nan_to_num(np.abs(np.array(mean_pred) - np.array(mean_emp)))
    ece = float((counts / counts.sum() * gaps).sum())
    return np.array(centers), np.array(mean_pred), np.array(mean_emp), counts, ece


def oriented_probabilities(pairs, margin: torch.Tensor, seed: int = 0):
    """Present each pair in a random A/B order so predictions span [0, 1] (otherwise chosen is always 'A').
    pred = sigma(r_A - r_B); empirical = fraction of annotators who preferred A."""
    rng = random.Random(seed)
    pred, emp = [], []
    for p, m in zip(pairs, margin.tolist()):
        if rng.random() < 0.5:
            pred.append(1 / (1 + math.exp(-m)))
            emp.append(p.p_human)
        else:
            pred.append(1 / (1 + math.exp(m)))
            emp.append(1 - p.p_human)
    return np.array(pred), np.array(emp)


def best_temperature(margin_oriented: np.ndarray, emp: np.ndarray):
    """Diagnostic: the scalar T for which sigma(margin / T) best matches annotator fractions (cross-entropy)."""
    best = (None, float("inf"))
    for T in np.exp(np.linspace(np.log(0.1), np.log(20), 400)):
        p = np.clip(1 / (1 + np.exp(-margin_oriented / T)), 1e-7, 1 - 1e-7)
        ce = -(emp * np.log(p) + (1 - emp) * np.log(1 - p)).mean()
        if ce < best[1]:
            best = (T, ce)
    return best


def plot_reliability(curves, path="reliability_diagram.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6.4, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "--", color="#888", lw=1, label="perfect calibration")
    colors = ["#2a6fdb", "#e07a1f", "#3a9d5d"]
    for (name, c), col in zip(curves.items(), colors):
        ok = ~np.isnan(c["mean_pred"])
        ax.plot(c["mean_pred"][ok], c["mean_emp"][ok], "o-", color=col, label=f"{name} (ECE {c['ece']:.3f})")
        axh.bar(c["centers"] + (list(curves).index(name) - 1) * 0.03, c["counts"], width=0.03, color=col)
    ax.set_ylabel("empirical fraction of annotators preferring A")
    ax.set_title("Bradley-Terry reliability diagram (DPO implicit reward)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    axh.set_xlabel("predicted P(A > B) = sigma(r_A - r_B)")
    axh.set_ylabel("pairs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


if __name__ == "__main__":
    print("USSE NOOSPHERE - Mission 04 Part 2 - Implicit Reward Evaluator")
    models = common.get_trained_models()
    val, ref, dpo = models["val"], models["ref"], models["dpo"]
    print(f"Validation pairs: {len(val)} (5 simulated annotators each, verbosity bias "
          f"lambda_len = {common.PlasmaPreferenceWorld().lambda_len})")

    banner("STEP 1: Implicit rewards  r_hat = beta * log(pi_theta / pi_ref)   (beta = 0.1)")
    res = evaluate_implicit_rewards(dpo, ref, val)
    print(f"mean r_hat(chosen)   = {res['mean_r_w']:+.3f}")
    print(f"mean r_hat(rejected) = {res['mean_r_l']:+.3f}")
    print(f"mean reward margin   = {res['mean_margin']:+.3f}")
    for i in range(3):
        p = val[i]
        print(f"  example {i}: prompt '{common.decode(p.prompt)}'\n"
              f"     chosen   r={res['r_w'][i]:+.2f}  '{common.decode(p.chosen)}'\n"
              f"     rejected r={res['r_l'][i]:+.2f}  '{common.decode(p.rejected)}'")
    ref_check = evaluate_implicit_rewards(ref, ref, val[:50])
    print(f"sanity: policy = reference gives r_hat == 0 everywhere: max |r| = {ref_check['r_w'].abs().max().item():.1e}")

    banner("STEP 2: Pairwise accuracy")
    print(f"agreement with human majority label : {res['acc_vs_human']:.1%}")
    print(f"agreement with hidden TRUE quality  : {res['acc_vs_truth']:.1%}  (on {res['n_strict']} pairs with unequal true quality)")
    print(f"(ceiling: the human labels themselves agree with the truth on {res['human_vs_truth']:.1%} of those pairs)")

    banner("STEP 3: Bradley-Terry calibration audit (reliability diagram + ECE)")
    pred, emp = oriented_probabilities(val, res["margin"])
    centers, mp, me, counts, ece = compute_calibration_curve(pred, emp)
    margin_or = np.log(pred / (1 - pred))
    half = len(val) // 2                                       # fit T on first half, evaluate on all (honest: also report held-out half)
    T, _ = best_temperature(margin_or[:half], emp[:half])
    pred_T = 1 / (1 + np.exp(-margin_or / T))
    _, mpT, meT, countsT, eceT = compute_calibration_curve(pred_T, emp)
    eceT_held = compute_calibration_curve(pred_T[half:], emp[half:])[4]
    ece_held = compute_calibration_curve(pred[half:], emp[half:])[4]
    oracle = np.array([p.p_true for p in val])
    rng = random.Random(0)
    flip = np.array([rng.random() >= 0.5 for _ in val])
    oracle_pred = np.where(flip, 1 - oracle, oracle)
    _, mpO, meO, countsO, eceO = compute_calibration_curve(oracle_pred, emp)
    print(f"{'bin':>11} {'n':>5} {'mean pred':>10} {'empirical':>10} {'gap':>7}")
    for c, n, a, b in zip(centers, counts, mp, me):
        if n:
            print(f"{c - .05:4.1f}-{c + .05:4.1f}  {n:5d} {a:10.3f} {b:10.3f} {a - b:+7.3f}")
    print(f"ECE (DPO implicit reward, raw)                  = {ece:.3f}")
    print(f"ECE after temperature scaling (T = {T:.2f}, fit on first half) = {eceT:.3f}")
    print(f"   held-out second half only: raw ECE {ece_held:.3f} -> temperature-scaled ECE {eceT_held:.3f}")
    print(f"ECE of the annotators' own BT model (oracle)    = {eceO:.3f}  <- noise floor with 5 votes per pair")
    over = np.nanmean(np.abs(mp - 0.5) - np.abs(me - 0.5))
    print(f"mean (|pred-0.5| - |empirical-0.5|) over bins = {over:+.3f} -> "
          f"{'OVER-confident' if over > 0 else 'UNDER-confident'} implicit reward")
    path = plot_reliability({
        "DPO implicit reward": dict(centers=centers, mean_pred=mp, mean_emp=me, counts=counts, ece=ece),
        f"DPO, temperature T={T:.2f}": dict(centers=centers, mean_pred=mpT, mean_emp=meT, counts=countsT, ece=eceT),
        "annotator BT oracle": dict(centers=centers, mean_pred=mpO, mean_emp=meO, counts=countsO, ece=eceO),
    })
    print(f"saved {path}")

    banner("SUMMARY")
    print(f"[PASS] Implicit rewards rank chosen above rejected on {res['acc_vs_human']:.1%} of held-out pairs.")
    print(f"[INFO] Raw BT probabilities: ECE {ece:.3f}; temperature T = {T:.2f} gives ECE {eceT:.3f}. "
          f"beta*log-ratio is a ranking signal, not a calibrated probability, unless rescaled.")
