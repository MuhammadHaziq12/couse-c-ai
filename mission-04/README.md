# Mission 04 — DPO, Verbosity Regularization & Steering Vector Control (Squad Solution)

**Squad:** Muhammad Haziq  **Course:** Conversational AI — WS 2026/27  
**Waypoint:** Betelgeuse & Orion Molecular Cloud Complex (SEC-04-ORI) — AURA Subsystem 04: Plasma Ignition & Ethical Steering Core

## Deliverables

| File | Station | Content |
|---|---|---|
| `01_DPO_Loss_Core.py` | Systems Architect | `get_batch_logps` (vectorised `torch.gather`, −100 mask), `DPOLoss` (logsigmoid), gather / stability / frozen-reference gradient tests |
| `02_Implicit_Reward_Evaluator.py` | Communications & Protocol Officer | `evaluate_implicit_rewards`, pairwise accuracy, Bradley-Terry reliability diagram, ECE, temperature scaling |
| `03_Length_Bias_and_SimPO.py` | Data & Payload Specialist | r_len diagnostic, `SimPOLoss` (β = 2.0, γ = 0.5), generation/verbosity audit, unbiased-label control, VRAM benchmark (CUDA) |
| `04_Activation_Steering_and_Audit.py` | Security & Ethics Sentinel | `extract_steering_vector` (LAT), `ActivationSteeringHook` (forward pre-hook), alignment-tax audit on Qwen2.5-0.5B-Instruct for α ∈ {−2, −1, 0, +1, +2} (+ −0.5, +0.5, +1.5) |
| `ps04_common.py` | Parts 1–3 | Synthetic plasma-containment preference task with known ground truth and biased simulated annotators, `TinyCausalLM`, SFT / DPO / SimPO training |
| `ps04_solution.ipynb` | All | Runs all four scripts (recorded outputs included) |
| `out_01.txt` … `out_04.txt` | All | Recorded terminal output (Google Colab, PyTorch 2.14.1, Tesla T4) |
| `out_04_v1_confounded.txt`, `steering_audit_v1_confounded.json`, `alignment_tax_audit_v1_confounded.png` | Security & Ethics Sentinel | Part 4 run 1 with a steering vector confounded by the answer word (kept as an ablation, see the doc §4.2) |
| `reliability_diagram.png`, `alignment_tax_audit.png`, `steering_audit.json` | Parts 2, 4 | Generated figures and audit data |
| `mission-04-doc.md` / `mission-04-doc.pdf` | All | Squadron documentation with method, results, interpretation and recorded output |

## Run it

```bash
cd mission-04
python 01_DPO_Loss_Core.py
python 02_Implicit_Reward_Evaluator.py        # trains reference + DPO (cached in ps04_ckpt/), writes reliability_diagram.png
python 03_Length_Bias_and_SimPO.py            # trains SimPO + control; VRAM benchmark needs a CUDA GPU
python 04_Activation_Steering_and_Audit.py    # downloads Qwen/Qwen2.5-0.5B-Instruct (~1 GB); GPU recommended
python 04_Activation_Steering_and_Audit.py --selftest   # offline mechanics test with a tiny random model
```

Requirements: PyTorch 2.4+, transformers, matplotlib, numpy. No API keys.

## Key results

- DPO implicit reward: 87.6 % pairwise accuracy (88.8 % vs. hidden true quality), ECE 0.048 (0.025 after temperature scaling).
- Verbosity: annotator bias is inherited by both DPO (+3.1 filler words) and SimPO (+3.6); r_len DPO +0.076, SimPO +0.283.
- VRAM (T4, 124M fp32): SimPO saves 48.3 % of model-weight memory, 18.1 % of peak training-step memory.
- Steering: Qwen2.5-0.5B agrees with 92 % of false claims under pressure. The answer-word-confounded vector reaches 75 % rejection at α = +0.5 but also rejects true claims; the balanced vector has no capability tax and no significant truthfulness gain. Details and operating bounds: `mission-04-doc.pdf`, Part 4.

## Squad Station Authorization

| Station Role | Officer | Sign-off |
|---|---|:-:|
| Systems Architect | Muhammad Haziq | ☒ |
| Communications & Protocol Officer | Muhammad Haziq | ☒ |
| Data & Payload Specialist | Muhammad Haziq | ☒ |
| Security & Ethics Sentinel | Muhammad Haziq | ☒ |

Commit message: `feat(ps04): restore AURA Subsystem 04 Ethical Steering Core (SEC-04-ORI)`
