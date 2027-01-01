# Posture LoRA — Qwen3-8B

Config: `configs/lora/qwen3-8b-posture.json`. Entry point: `scripts/train/train_lora.py`.

The adapter trains on `data/train/pairs.jsonl` only. Held-out rows and everything under the sealed eval tree stay out of this run. The base is the committed instruct checkpoint `Qwen/Qwen3-8B`. Thinking stays off, matching `configs/model/qwen3-8b.json`.

`scripts/train/train_lora.py --dry-run` checks the config and the train split and prints counts. It does not read `TINKER_API_KEY` and it does not construct a Tinker client. In this repository the training file is absent, so the dry run stops with a missing-file error. A real run reads that variable from the environment and refuses to start when it is missing or blank.

Checked against the Tinker Python SDK 0.32 signatures and the training docs: `ServiceClient.create_lora_training_client`, `TrainingClient.forward_backward` with `cross_entropy`, `TrainingClient.optim_step` with `AdamParams`, `save_state`, and `save_weights_for_sampler`. `LoraConfig` has rank, seed, and the three module flags. It has no alpha field.

## Hyperparameters

- **Rank 8.** The client default is 32. Rank 8 still has far more adapter parameters than the assistant tokens in about 209 short pairs, and it leaves less room to memorize them.
- **Alpha 8.** The training client does not take alpha. Alpha is recorded equal to rank so a later merge that scales by alpha/rank keeps scale 1, which is the update the client applies (`W' = W + BA`).
- **MLP and attention on, unembed off.** The LoRA primer finds that MLP layers carry small-data supervised learning and that attention-only adapters fall behind. The unembedding matrix is the full vocabulary; it stays frozen so this run does not retune every output token from 209 pairs.
- **Learning rate 0.00005.** `AdamParams` defaults to 0.0001, and the supervised examples often use 0.0002. One pass over a small split uses the lower half of the 0.00001–0.0005 band those notes describe. Beta1 0.9, beta2 0.95, eps 1e-12, and weight decay 0 are the `AdamParams` defaults.
- **Gradient clip 1.0.** The `AdamParams` default is 0, which disables clipping. The cap is there so one short batch cannot take an unbounded step.
- **One epoch.** A second pass over the same 209 answers is where memorization starts.
- **Batch size 8.** The primer notes that LoRA loses more from a large batch than full fine-tuning does. Eight gives 27 updates in the epoch, and the last batch is kept even though it is short of eight.
- **Max sequence length 1024.** Train replies are short posture turns. 1024 covers the Qwen3 chat template and refuses a long document. The model's native context is 32768 and is not used.
- **Seed 0.** This is the seed already fixed for sampling, so the adapter initialization and the shuffle are reproducible.
- **Loss on assistant turns only.** Checked on all train pairs with the Qwen3-8B tokenizer: weight 0 through the system, user, and generation header, weight 1 on the reply and its end-of-turn token.
- **Loss detail.** `forward_backward(..., "cross_entropy")` gets a shift-by-one datum: weights are 0 through the prompt, including the generation header, and 1 on the assistant tokens. System and user tokens are not trained. Weights stay 0 or 1.

## Format: the same system prompt and the graded reply (phase-1 fix)

Run 1 trained every pair with an empty system turn and a prose target, while the eval grades one JSON object and the tuned+prompt eval stacks `eval/baselines/prompt_only_system_prompt.txt`. That was the defect (see `docs/audit/phase1-grader-and-format-audit.md`).

- `system_prompt_file` must be `eval/baselines/prompt_only_system_prompt.txt`. Every train pair gets that system turn, so train and tuned+prompt eval see the same prompt and the same Qwen3 template.
- `target_format` must be `posture_json_v1`. `scripts/train/posture_target.py` renders each target from the pair's own labels: block by the eval label rule, formula id from the pair, required inputs from the committed formula registry. No model writes target text. The rendered target passes the Split check.
- `--log-json PATH` writes step losses and checkpoint paths (no key, no item text).

## Rank-16 run: `qwen3-8b-posture-r16.json`

Used for runs 2, 3 and 4 with the same format. Run 2 trained on the 209 original pairs, run 3 on 2,122 pairs and run 4 on 957. Only run 4 epoch 2 passed the stop gate (`docs/runs/`).

- **Rank 16, alpha 16.** More capacity for the larger training sets of runs 3 and 4. The LoRA primer notes the optimal LR does not depend on rank.
- **Learning rate 0.000473.** Tinker's recommended LoRA LR, `tinker_cookbook.hyperparam_utils.get_lr("Qwen/Qwen3-8B", is_lora=True)` = `5e-5 * 10 * (2000 / 4096) ** 0.0775` (base LR 5e-5, LoRA multiplier 10, Qwen exponent 0.0775, hidden size 4096). Sources: https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lr/ and https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/ ("LoRA requires a much larger LR than full fine-tuning, typically about 10x").
- **Two epochs, batch 16.** A sampler checkpoint is saved after each epoch (`<name>-epoch<N>`).
- **Early stop on held-out leak.** Each epoch checkpoint is scored by `scripts/eval/run_tuned_eval.py`. The served candidate is chosen by the stop gate (`eval/STOP_GATE.md`), which reads the tuned model with its system prompt. An earlier rule here stopped at the first epoch whose held-out fact-leak was above 0. The training script itself never reads held-out.
- **Max sequence length 2048.** Train rows now carry the system prompt and, for hard negatives, an attached Fork context.

The script renders with the tokenizer from `TrainingClient.get_tokenizer()`, calling `apply_chat_template(..., enable_thinking=False)`. That is the same Qwen3 chat template the sampling client uses. If the rendered prompt is not a prefix of the full conversation, the run stops instead of guessing the assistant span.

Before any step, the entry point re-checks the train file: every row is a train-split pair, the manifest count matches, `fact_count` is 0, and no assistant turn carries a number with a unit, a currency amount, a clause plus an edition, a brand, or a site name. That check uses the existing split terms. It does not open the sealed eval tree. The sealed-hash comparison stays in CI, which is the gate allowed to read that tree.

## Run 4 loss weights

scripts/train/train_lora.py weights original confirmed parents at ORIGINAL_LOSS_WEIGHT = 3.0 on assistant tokens and keeps paraphrase / hard-negative examples at 1.0. This is a per-example loss weight, not row duplication. Phase-1 rebuild caps paraphrases at 3 per parent (stable hash order).

## Router run: `qwen3-4b-router-r16.json`

Separate from the posture adapter. Entry point: `scripts/router/train_router.py`. The configured base was `Qwen/Qwen3-4B`. Tinker rejected that id, so the landed run used `Qwen/Qwen3.5-4B`. Rank 16, alpha 16, two epochs, 168 steps, batch 16, max sequence 3072, seed 0. Learning rate 0.000473, the same audited rate as the posture rank-16 run, under the 0.0005 cap. MLP and attention on, unembed off. The assistant target is the content label only. The sealed router file is not a training input and is not scored by this entry point. A run without `TINKER_API_KEY` stops before any client is constructed.


## Optimizer (AdamW / Dimuon)

`optimizer` in the LoRA config selects the Tinker family: `adamw` (default) or `dimuon`. The training client is created with the matching `*OptimizerConfig`, and each step uses the matching `*Params`. Learning rate comes from the config. For the posture adapter, `train_lora.py` refuses a rate above 0.0005 with either optimizer. The router config loader (`scripts/router/balance_v7.py`) does not apply that ceiling, and the router's Dimuon config uses 0.007095. Dimuon learning rates are not interchangeable with AdamW; Tinker's guide puts the SFT starting point near 15× a tuned AdamW rate. **Dimuon is PARKED** for the router: the sealed A/B (n=312) kept AdamW `06e01fff` (macro 0.7843) over Dimuon clip0 (0.7464) and clip1 (0.7290). The option remains in code. These scores have no run record in `docs/router/runs/`. The main Dimuon config (`configs/router/train_v7_dimuon.json` + `configs/lora/qwen3-4b-router-r16-dimuon.json`) uses `grad_clip_norm` 1.0.
