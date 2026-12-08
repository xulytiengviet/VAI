# Architecture / scientific scope

Source: Viettel AI & NVIDIA (2026), arXiv:2612.05507v1, Figure 2 and sections 3–6.

The upstream model is a pretrained 120B-A12B MoE. This independent repository does not include the original MoE, weights, tokenizer, data, hardware or training stack. The simulator has TWO separate toy subsystems: a smoothed bigram language model for CPT and a per-task categorical policy for SFT/RLVR/OPD. There is no transfer of bigram weights into the categorical policy, no actual transformer or 128K attention. Each fixture action stands for a single generated token; teacher is an artificial oracle. All measurements are fixture measurements, not generalization.

| Stage | Paper | Simulator |
|---|---|---|
| CPT §3 | Next-token NLL, 60/40 token mix, Megatron Bridge | Weighted bigram counts, held-out recombinations, PPL |
| SFT §4.1 | Assistant-only token loss, 8K then 128K, sample-normalized | Categorical cross entropy, 85/15 sample replay, short evidence fixture |
| RLVR §4.2 | REINFORCE++ group centering/global std, PPO asymmetric clip, 8 rollouts | Actual sampled actions and gradient updates, exact fixture verifiers, no code execution |
| OPD §4.3 | Same-tokenizer teacher logprob minus old student logprob, GRPO | Fixed oracle action distribution, group advantage, clipped gradient |
| MTP §5 | Frozen backbone, 5-step training, 3-step drafts | Independent offset counts; frozen policy; no speed benchmark |
| PTQ §6 | FP8 and NVFP4 hardware calibration | Simulated int4 symmetric rounding and reconstruction error |

RLVR: R=Renv+0.2 Rrep; center within prompt group, standardize over batch. Invalid internal format penalty min(A+w,w), w=-2.5. PPO ratio clipped at [0.8,1.28]. OPD: A=clip(0.8*GRPO+log teacher-log old,-20,20), invalid penalty -1.5. Zero-variance groups produce zero. In this simulator a single action represents one token, so no turn localization beyond that action. The clip gate implements zero gradient in the saturated branch.

For a real reproduction use Megatron Bridge for CPT/SFT, NeMo RL + NeMo Gym for RLVR/OPD, vLLM for rollouts; obtain licensed base and teacher checkpoints, document provenance, deduplicate train/eval, freeze independent tests, validate shared tokenizer IDs, record versions and data hashes. No real adapter is included yet. Evaluate forgetting with ln(PPL_after/PPL_before) on identical tokenizer; for alternate tokenizers compare bits per byte. Safety, hallucination, retrieval and generalization need real held-out evaluation. Do not execute arbitrary generated code outside an isolated sandbox.

Optional research extension (not in paper or implemented): CVNSS4.0/Base27 as separate reversible data representation experiment; retain canonical Unicode and unchanged tokenizer baseline, compare tokenization and bits/byte; new tokenizer requires embedding adaptation and explicit cross-tokenizer OPD mapping. Balanced trits are not NVFP4.
