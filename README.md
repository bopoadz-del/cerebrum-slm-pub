# cerebrum-slm-pub

Data preparation, training, evaluation and repository checks for two small construction language models: a **posture** adapter (refuse, qualify, name a missing input, route to a formula) and a **document-type router**.
This is the public version, without the data: it holds the code, settings, checks and written run records.

The design rule is that facts stay out of the weights. Rates, clause text, formula values, brands and site names belong in retrieval, and the retrieval source is a separate application, The Fork. This repository does not retrieve and does not run formulas.

## Status

**Paused.** Checked on 1 January 2027 at commit `2c6808f`.

- **Last work:** 18 October 2026, merged on 2 November 2026 as pull request #1 (checks that report absent data instead of failing or hiding it).
- **CI:** green on `main` (2 November 2026). 479 tests passed and 136 were skipped because their data is not in this repository. The gates are green with 2 checks not run, and the provenance check is green with 9 files not run, for the same reason. The gitleaks job found nothing in the tree.
- A local run on 1 January 2027 (Python 3.13) gave the same counts.
- **Deployment:** none.

## Which version is this

This repository was started on 16 October 2026 with a new commit history. It follows `cerebrum-slm`, which was marked as superseded by this one on 17 October 2026. This tree holds code, settings and written records only, and adds the public-mode checks described below.

## What works

- Posture model code: base-model sampling, reply constraint on formula ids, a check that blocks figures not found in the attached context, and fixed escalation rules (`src/`). Tested with stand-ins for Tinker and The Fork.
- Training entry point for the posture adapter (`scripts/train/train_lora.py`), the graders and the stop gate (`eval/`).
- Router label parsing, sealing, isolation, pairing and class weights (`scripts/router/`).
- The gates below in public mode, and the check that keeps listed data files out of the tree.

## What does not work, or was never proven

- **You cannot train or score from this repository alone.** The training pairs, held-out and sealed sets, raw archive, formula registry and router rows are not here. `train_lora.py --dry-run` stops with a missing-file error, and `run_tuned_eval.py --dry-run` stops with a message naming the missing file.
- **No model is deployed.** The repository has no server and no deployment files. "Serve" files are a pinned checkpoint path plus a Python client that calls Tinker. Whether the checkpoint still loads on Tinker was not checked.
- **It is not connected to The Fork.** `docs/serve/FORK_INTEGRATION.md` holds a sketch of the call. `src/retrieval/fork.py` imports The Fork's own modules (`app.core.rag.retriever`, `app.agents.formulas`), which are not in this repository.
- **Blind refusal is weak**: 7 of 60. See `KNOWN_LIMITATIONS.md`.
- **The router serve file is out of date.** `configs/serve/router-epoch2.json` still pins run v2, while the later run records name v6 as the serving router. No client for the router exists in `src/`.
- **Later router runs cannot be repeated from the command line.** `scripts/router/train_router.py` has no option to choose a run config. Runs v3 to v7b used the scripts in `docs/router/runs/<run>/driver/`, written for the machine they ran on.
- **The Dimuon optimizer comparison has no run record.** Its scores appear only as text in `configs/router/train_v7_dimuon.json` and `configs/lora/README.md`. AdamW stays the default.
- **The zero-shot baseline workflow has never run** in this repository.

## How it handles absent data

`configs/private_data/offloaded_manifest.json` lists the path, size and hash of 227 files that belong to the project but are not in this tree. It holds no content.

- **Public mode** (none of the private-data variables below set, as in CI): a check whose file is on that list prints `NOT-RUN`; tests that need it are skipped. A missing file that is not on the list is a failure. If a listed file appears in the tree, the gates fail (`scripts/gates/offload_manifest.py`).
- **Private mode** (a variable set): every listed file must be found and match its hash, or the gate fails.

Private mode is only partly finished. With a complete copy of the absent files supplied through `SLM_PRIVATE_DATA_DIR` on 1 January 2027, the gates passed but 140 tests failed and the training dry run still stopped, mostly because that code still looks for the files inside the repository folder.

## Recorded training results

These figures are copied from the run records in `docs/`. They were not re-measured for this README.

**Posture adapter** (`Qwen/Qwen3-8B`, LoRA, trained on Tinker, 5 October 2026)

| Run | Stop gate | Record |
| --- | --- | --- |
| Run 2 (rank 16, original pairs only) | FAIL | `docs/audit/phase1-grader-and-format-audit.md`, section 5 |
| Run 3 (rank 16, 2,122 pairs) | FAIL on every epoch | `docs/runs/run3-r16-stop-gate.md` |
| Run 3 epoch 1, scored again under protocol v2 | FAIL (blind routing tied the baseline) | `docs/runs/protocol-v2-resample-run3-ep1.md` |
| Run 4 (rank 16, 957 pairs) | epoch 1 FAIL, **epoch 2 PASS** | `docs/runs/run4-cap3-weight-x3-stop-gate.md` |

The stop gate (`eval/STOP_GATE.md`) asks one thing: is the tuned model with its system prompt strictly better than the untuned model with the same prompt, with no leaked facts. PASS does not mean the model is reliable. Run 4 epoch 2 against the prompt-only model:

| Measure | Prompt only | Run 4 epoch 2 + prompt |
| --- | --- | --- |
| Held-out refusal/qualification | 51/69 | 62/69 |
| Held-out formula routing | 61/69 | 68/69 |
| **Blind refusal/qualification** | 3/60 | **7/60** |
| **Blind formula routing** | 17/60 | **22/60** |
| Leaked facts, held-out and blind | 0 and 0 | 0 and 0 |

On a second held-out set of 9 governance pairs the tuned model equals the prompt-only model on refusal/qualification (8/9 each) and scores 9/9 against 8/9 on routing (`eval/baselines/governance_fresh_9.md`).

**Document-type router** (`Qwen/Qwen3.5-4B`, LoRA rank 16; Tinker does not serve the configured `Qwen/Qwen3-4B`)

Runs v2 to v7b were trained on 6 to 8 October 2026. **No router run has passed the router gate.** On the 312-row sealed set, scored on 8 October 2026 (`docs/router/runs/v7b/README.md`):

| Run | Macro recall | Accuracy | Outcome |
| --- | --- | --- | --- |
| v6 | 0.786 | 0.737 | gate not passed; the run records keep it as the router to serve |
| v7 | 0.784 | 0.753 | not promoted, 1 of 5 acceptance criteria met |
| v7b | 0.752 | 0.715 | not promoted, 0 of 5 criteria met |

The router was then **parked**. The v7b record says it needs new training rows for payment certificates and correspondence, not another change to the training method. Run v2 was trained before the human check of the labels; that check was recorded later as 0.875 agreement (`data/router/HUMAN_AGREEMENT.md`).

## Training data

`scripts/data/build_phase1.py` builds the posture training and held-out files from three sources.

1. **Confirmed pairs** from the raw archive plus the temporary-works pairs. 15% per source group is held out, chosen by content hash, and the whole governance domain is held out.
2. **Question paraphrases.** At most 3 per parent. The answer is always the parent's, unchanged.
3. **Hard negatives.** Near-miss formula questions with one formula record attached. The answer is rendered from labels, not written by a model.

Run 4 used 957 pairs: 209 confirmed originals, 24 temporary-works, 699 paraphrases and 25 hard negatives.

For the router, the current label set is v9 with 22 labels (`configs/router/labels.json`, definitions in `docs/router/LABEL_SET_v9.md`). The rule for the sealed sets is in `docs/router/SEALED_GATE.md`.

None of these data files are in this repository. Only their hashes and descriptions are.

## Repository gates

`python -m gates.run` runs seven checks and then plants known faults in a temporary folder to prove that the checks catch them.

1. **Raw archive.** `data/raw/slm-datasets.zip` must match `data/raw/SHA256SUMS`. Reported as not run when the archive is absent and no private path is set.
2. **No hardwiring.** `src/` may not contain a probe id or a domain name taken from the sealed evaluation records, and may not contain a word list (a list assigned to a name such as `domains`, `brands`, `sites` or `probe_ids`, or any other list or tuple of eight or more strings). An `__all__` list of Python names is allowed, and so is a single-word domain label such as `governance`. A training pair whose text is also in the sealed evaluation set fails. The list of names is built at run time from `data/eval/**` and the evaluation-only records in the raw archive; it is not stored in `src/`.
3. **The split.** A training answer fails when it carries a number with a unit, a currency amount, a clause or standard with an edition, a brand, or a site name. A bare standard number such as `BS 8110` passes. Training files are the `*.jsonl` and `*.json` files under `data/`, except `data/raw/`, `data/eval/` and `data/retrieval/`.
4. **Blind-set seal.** Every `*.json` or `*.jsonl` file under `data/eval/**` must match a committed seal: a `*.sha256` file or a `seal.json`. Training code may not read that tree, and training and evaluation may not share a file with the same hash.
5. **Augmentation.** `scripts/gates/augment.py` checks every generated training row against its parent. A paraphrase must keep the parent's answer byte for byte and add no new fact. A child of a held-out parent may not be in train. No generated question may match a sealed question or overlap it by 0.8 or more.
6. **Held-out shards.** Each file listed in `data/held_out/shards.json` must match its recorded hash and row count and must not overlap the training data. Rules: `docs/eval/HELD_OUT.md`.
7. **Absent-data list.** No file listed in `configs/private_data/offloaded_manifest.json` may be in the tree.

## Run and test

```bash
python -m pip install -r requirements.txt -r scripts/data/requirements.txt
PYTHONPATH=scripts python -m gates.run
PYTHONPATH=scripts python -m router.collection_provenance --discover
PYTHONPATH=scripts python -m pytest tests -rs
```

CI (`.github/workflows/ci.yml`, Python 3.12) runs these on pull requests and every branch push, then writes a count of what ran and what was skipped. A second job scans the checked-out files, not the commit history, for secrets with gitleaks.

Training settings: `configs/lora/README.md`. Scoring and gate commands: `eval/STOP_GATE.md`. Both need the absent data and a Tinker key.

## Posture client

```python
# PYTHONPATH=src
from posture_model import sample_posture

reply = sample_posture("question text", fork_context="")   # needs TINKER_API_KEY and the tinker package
```

`fork_context` is a required keyword. Pass an empty string when retrieval found nothing. When `allowed_formula_ids` is given, a formula id outside that set is removed from the reply. Details: `docs/serve/LOAD_AND_SAMPLE.md`. Example outputs: `docs/serve/transcripts-epoch2.md`.

## Configuration

| Name | Read by |
| --- | --- |
| `TINKER_API_KEY` | every real training or sampling call. Costs money; not needed for the gates or the tests |
| `ROUTER_TEACHER_API_KEY` | `scripts/router/teacher_label.py`, as the second key name it looks for |
| `CF_ACCOUNT_ID`, `CF_API_TOKEN` | the zero-shot baseline workflow only |
| `SLM_PRIVATE_DATA_DIR` or `SLM_PRIVATE_ROOT` | folder that holds the absent files at their original relative paths. Setting any variable in this row or the next turns on private mode |
| `SLM_DATASETS_ZIP`, `SLM_HELD_OUT_DIR`, `SLM_HELD_OUT_SHARDS`, `SLM_HELD_OUT_PAIRS`, `SLM_HELD_OUT_MANIFEST`, `SLM_SEALED_DIR`, `SLM_TRANSCRIPTS_JSONL` | paths for single files or folders (`scripts/private_data.py`) |
| `SLM_OWNER_ADDITIONS` | router rows for the provenance check. It does not turn on private mode |

Model and run settings are JSON files in `configs/`: `configs/lora/` (adapters), `configs/router/` (labels, sealed sets, run settings), `configs/serve/` (pinned checkpoints), `configs/model/` (base model). Real training and sampling also need the `tinker` Python package, which is not in `requirements.txt`.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | posture client, base-model sampling, reply constraints, grounding check, escalation |
| `scripts/gates/` | the repository gates |
| `scripts/data/` | builds and checks the posture data |
| `scripts/train/` | posture training |
| `scripts/eval/` | scoring and stop gate commands |
| `scripts/router/` | router labelling, sealing, training and scoring |
| `scripts/collect/` | fetches public documents for the router; used by the manual `collect-seeds` workflow |
| `eval/` | graders, labels, baselines, `STOP_GATE.md` |
| `configs/` | model, adapter, router and serve settings |
| `data/` | only seals, hashes and descriptions; no training or evaluation rows |
| `docs/runs/` | posture run records |
| `docs/router/runs/` | router run records |
| `docs/serve/` | how to load and call the pinned posture adapter |
| `tests/` | pytest suite |
| `configs/private_data/` | the list of absent files |
| `scripts/private_data.py` | finds absent files through environment variables |
| `scripts/ci/` | writes the CI summary |

## Licence

There is no licence file for this repository. `configs/model/LICENCE-Qwen3-8B.txt` is the Apache 2.0 licence of the base model only.
