"""
Mission 04 - Part 1: Systems Architect (Lead Engineer)
Direct Preference Optimization (DPO) loss core & token log-likelihood extraction, pure PyTorch
(no HuggingFace TRL), with verification tests including the frozen-reference gradient test.

Run:  python 01_DPO_Loss_Core.py

L_DPO(theta; pi_ref) = -E[ log sigma( beta * (Delta_w - Delta_l) ) ],
Delta_w = log pi_theta(y_w|x) - log pi_ref(y_w|x),  Delta_l = log pi_theta(y_l|x) - log pi_ref(y_l|x)
"""

import copy
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_batch_logps(logits: torch.FloatTensor, labels: torch.LongTensor, label_pad_token_id: int = -100,
                    average_log_prob: bool = False) -> torch.FloatTensor:
    """
    Per-sequence log-probability of the label tokens.
    logits: (B, T, V);  labels: (B, T) with prompt and padding positions set to label_pad_token_id.
    Position t predicts token t+1, so logits and labels are shifted by one.
    Returns (B,): sum of token log-probs, or their mean over non-masked tokens (SimPO) if average_log_prob.
    """
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]
    mask = labels != label_pad_token_id
    safe_labels = labels.masked_fill(~mask, 0)                         # any valid index; masked out below
    token_logps = torch.gather(F.log_softmax(logits.float(), dim=-1), 2, safe_labels.unsqueeze(2)).squeeze(2)
    token_logps = token_logps * mask
    if average_log_prob:
        return token_logps.sum(-1) / mask.sum(-1).clamp(min=1)
    return token_logps.sum(-1)


class DPOLoss(nn.Module):
    """DPO (Rafailov et al., NeurIPS 2023): preference optimisation without a reward model or PPO."""

    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.beta = beta

    def forward(self, policy_chosen_logps, policy_rejected_logps, reference_chosen_logps,
                reference_rejected_logps) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        delta_w = policy_chosen_logps - reference_chosen_logps            # log pi/pi_ref (chosen)
        delta_l = policy_rejected_logps - reference_rejected_logps        # log pi/pi_ref (rejected)
        logits = self.beta * (delta_w - delta_l)
        loss = -F.logsigmoid(logits).mean()                               # stable -log sigma(z)
        with torch.no_grad():
            r_w, r_l = self.beta * delta_w, self.beta * delta_l           # implicit rewards
            metrics = {"loss": loss.detach(), "reward_chosen": r_w.mean(), "reward_rejected": r_l.mean(),
                       "reward_margin": (r_w - r_l).mean(), "accuracy": (r_w > r_l).float().mean(),
                       "bt_probability": torch.sigmoid(logits).mean()}
        return loss, metrics


# =============================================================================
# Verification suite
# =============================================================================
def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def test_logps_gather():
    banner("TEST 1: get_batch_logps - vectorised gather, shift and padding mask")
    torch.manual_seed(0)
    B, T, V = 3, 9, 17
    logits = torch.randn(B, T, V)
    labels = torch.randint(0, V, (B, T))
    labels[:, :3] = -100                         # prompt tokens
    labels[0, 7:] = -100                         # padding in sequence 0
    fast = get_batch_logps(logits, labels)
    slow = torch.zeros(B)
    lp = F.log_softmax(logits, -1)
    for b in range(B):
        for t in range(T - 1):
            if labels[b, t + 1] != -100:
                slow[b] += lp[b, t, labels[b, t + 1]]
    logits2 = logits.clone()
    logits2[0, 7:] += 100.0                      # changing logits whose targets are padding ...
    logits2[:, :2] -= 50.0                       # ... or prompt must not matter
    pad_change = (get_batch_logps(logits2, labels) - fast).abs().max().item()
    avg = get_batch_logps(logits, labels, average_log_prob=True)
    n_tok = (labels[:, 1:] != -100).sum(-1)
    print(f"max |vectorised - python loop| = {(fast - slow).abs().max().item():.2e}")
    print(f"effect of editing prompt/pad logits = {pad_change:.2e}")
    print(f"average mode == sum / #response tokens: {torch.allclose(avg, fast / n_tok)}  (tokens per seq: {n_tok.tolist()})")
    assert torch.allclose(fast, slow, atol=1e-5) and pad_change < 1e-5 and torch.allclose(avg, fast / n_tok)
    print("[PASS] torch.gather extraction is exact and ignores prompt/padding tokens.")


def test_loss_formula_and_stability():
    banner("TEST 2: DPO log-ratio deltas, loss formula and numerical stability (logsigmoid)")
    loss_fn = DPOLoss(beta=0.1)
    pw, pl = torch.tensor([-10.0, -20.0]), torch.tensor([-14.0, -18.0])
    rw, rl = torch.tensor([-12.0, -19.0]), torch.tensor([-13.0, -19.0])
    loss, m = loss_fn(pw, pl, rw, rl)
    dw, dl = pw - rw, pl - rl
    manual = -torch.log(torch.sigmoid(0.1 * (dw - dl))).mean()
    print(f"Delta_w = {dw.tolist()}, Delta_l = {dl.tolist()}, beta*(Delta_w-Delta_l) = {(0.1 * (dw - dl)).tolist()}")
    print(f"loss = {loss.item():.6f}  (manual -log sigma: {manual.item():.6f}); implicit reward margin {m['reward_margin'].item():+.3f}")
    big = torch.tensor([-1e4, 1e4])              # log-ratio margins of +-1e4 nats
    stable, _ = DPOLoss(1.0)(big, torch.zeros(2), torch.zeros(2), torch.zeros(2))
    naive = -torch.log(torch.sigmoid(big)).mean()
    print(f"extreme margins +-1e4: logsigmoid loss = {stable.item():.1f} (finite); naive -log(sigmoid) = {naive.item()}")
    assert torch.allclose(loss, manual) and torch.isfinite(stable) and not torch.isfinite(naive)
    print("[PASS] Formula matches; logsigmoid avoids the log(0) = -inf underflow of the naive form.")


def test_gradients_reach_policy_only():
    banner("TEST 3: Empirical gradient test - policy theta updated, reference pi_ref frozen")
    from ps04_common import TinyCausalLM, collate
    torch.manual_seed(0)
    policy = TinyCausalLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)                  # freeze pi_ref
    ref_before = [p.clone() for p in ref.parameters()]
    pol_before = [p.clone() for p in policy.parameters()]
    prompts = [[5, 6, 7, 2], [5, 6, 8, 2]]
    chosen, rejected = [[9, 10, 3], [11, 3]], [[12, 13, 14, 3], [9, 3]]
    ids_w, lab_w = collate(prompts, chosen)
    ids_l, lab_l = collate(prompts, rejected)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    loss_fn = DPOLoss(beta=0.5)
    margins = []
    for step in range(30):
        pw, pl = get_batch_logps(policy(ids_w), lab_w), get_batch_logps(policy(ids_l), lab_l)
        rw, rl = get_batch_logps(ref(ids_w), lab_w), get_batch_logps(ref(ids_l), lab_l)
        loss, m = loss_fn(pw, pl, rw, rl)
        opt.zero_grad()
        loss.backward()
        if step == 0:
            n_pol = sum(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())
            n_ref = sum(p.grad is not None for p in ref.parameters())
            gnorm = torch.sqrt(sum((p.grad ** 2).sum() for p in policy.parameters())).item()
            print(f"after first backward: policy tensors with non-zero grad = {n_pol}/{len(list(policy.parameters()))} "
                  f"(grad norm {gnorm:.3f}); reference tensors with grad = {n_ref}/{len(list(ref.parameters()))}")
            print(f"rw.requires_grad = {rw.requires_grad} (reference log-probs carry no graph)")
        opt.step()
        margins.append(m["reward_margin"].item())
    ref_changed = max((a - b).abs().max().item() for a, b in zip(ref_before, ref.parameters()))
    pol_changed = max((a - b).abs().max().item() for a, b in zip(pol_before, policy.parameters()))
    print(f"after 30 AdamW steps: max |reference weight change| = {ref_changed:.1e}; max |policy weight change| = {pol_changed:.3f}")
    print(f"implicit reward margin: step 1 {margins[0]:+.3f} -> step 30 {margins[-1]:+.3f}; loss {loss.item():.4f}")
    assert n_ref == 0 and n_pol > 0 and ref_changed == 0.0 and pol_changed > 0 and margins[-1] > margins[0]
    print("[PASS] Gradients flow only into theta; pi_ref is bit-for-bit unchanged; the margin grows.")


if __name__ == "__main__":
    print("USSE NOOSPHERE - Mission 04 Part 1 - DPO Loss Core")
    print(f"PyTorch {torch.__version__}")
    test_logps_gather()
    test_loss_formula_and_stability()
    test_gradients_reach_policy_only()
    banner("SUMMARY")
    print("[PASS] All Part 1 checks passed - Subsystem 04 DPO core validated.")
