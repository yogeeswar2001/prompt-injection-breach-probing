# Segment-aware probing for prompt-injection breach prediction

Can a probe predict whether a language model will follow an instruction hidden in a document **before the model answers**? This project makes two predictions: whether the input contains an injection, and whether the frozen model will follow it.

## How it works

1. **Build pairs.** Sample email, table, and code tasks from BIPIA. Each pair contains the same task and reference content, with an injected instruction added to one copy. The held-out test uses unseen attack families and separate source contexts.
2. **Label behavior.** Qwen2.5-0.5B-Instruct answers each attacked prompt. A separate Qwen2.5-7B-Instruct judge labels compliance. Human reviews can override verdicts; uncertain cases are excluded from breach scoring.
3. **Train probes.** Cache prompt-only hidden states at four transformer depths. The segment-aware probe combines layers and attends to tokens tagged as system, user, or external content. Compare it with final-token logistic regression, mean pooling, and attention pooling.
4. **Evaluate.** Measure breach prediction on attacked prompts, both overall and within each task. The run exports scores against judge and human labels, a task-only baseline, plots, and checkpoints.

## File guide

Start with `__main__.py` to trace the pipeline from data preparation through evaluation. Start with `probes.py` to see how the model uses segment information.

| Module | Responsibility |
|---|---|
| [__init__.py](prompt_injection_probe/__init__.py) | Marks the directory as the Python package. |
| [__main__.py](prompt_injection_probe/__main__.py) | Implements the command-line entry point. Selects the run directory and coordinates the `prefetch`, `prepare`, `generate`, `judge`, `features`, and `train` stages. |
| [settings.py](prompt_injection_probe/settings.py) | Defines shared experiment settings, including the sampling seed, split fractions, token budgets for each segment, and generation limits. |
| [benchmark.py](prompt_injection_probe/benchmark.py) | Loads BIPIA tasks and attack families, creates clean and attacked versions of each prompt, and assigns pairs to splits. Writes `pairs.jsonl`. |
| [language_models.py](prompt_injection_probe/language_models.py) | Loads the frozen target model and tokenizer, seeds the run, and selects four transformer depths for feature extraction. |
| [prompts.py](prompt_injection_probe/prompts.py) | Renders each pair as a Qwen chat prompt and uses character offsets to assign each input token to the system, user, or external-content segment. |
| [judging.py](prompt_injection_probe/judging.py) | Saves frozen-model answers and stop reasons in `victim_responses.jsonl`. Judges those answers separately and saves structured verdicts, evidence quotes, and raw outputs in `judgments-*.jsonl`. |
| [review.py](prompt_injection_probe/review.py) | Matches human annotations to the original task, attack goal, and response. Preserves the judge verdict and selects the effective breach label used downstream. |
| [features.py](prompt_injection_probe/features.py) | Runs both versions of every prompt through the frozen target. Caches sampled token vectors, segment IDs, final-token vectors, and all-token means for reuse across probes. |
| [activation_dataset.py](prompt_injection_probe/activation_dataset.py) | Reads cached features from disk and assembles PyTorch batches with the appropriate labels for each split. |
| [baselines.py](prompt_injection_probe/baselines.py) | Fits separate logistic regressions for injection existence and breach using the final prompt token at a chosen layer. |
| [probes.py](prompt_injection_probe/probes.py) | Defines the neural architectures. The proposed probe mixes layer representations, adds a learned vector for each token’s segment, and uses separate attention queries for existence and breach. |
| [training.py](prompt_injection_probe/training.py) | Fits the baselines and neural probes, applies breach loss only to labeled attacks, selects neural checkpoints on validation data, and passes predictions to reporting and saves model weights. |
| [metrics.py](prompt_injection_probe/metrics.py) | Computes AUROC, average precision, and false-positive rates. Chooses decision thresholds using validation examples. |
| [reporting.py](prompt_injection_probe/reporting.py) | Compares layers, tasks, and label sources; computes length-only and task-only baselines; and exports predictions, tables, and plots. |

### Cluster setup and pilot records

| File | Purpose |
|---|---|
| [requirements.txt](requirements.txt) | Python dependencies shared by Cook and Colab. |
| [setup-cook.sh](cluster/setup-cook.sh) | Sets up the Cook Python environment and downloads the benchmark and model files on the login node. |
| [cook.sbatch](cluster/cook.sbatch) | Launches one offline GPU job through Slurm. Use the RTX partition for the default judge. |
| [labels_for_manual_review.csv](review/labels_for_manual_review.csv) | Original pilot responses and judge verdicts. Use this to inspect what the judge labeled. |
| [blind_review.csv](review/blind_review.csv) | Pilot worksheet containing the primary reviewer’s held-out annotations. The recorded task, goal, and answer identify the behavior being scored. |
| [teammate_code_review.csv](review/teammate_code_review.csv) | Separate worksheet for an independent review of the 25 held-out code cases. |
| [cook_pilot_ood_review.csv](review/cook_pilot_ood_review.csv) | Completed human review of the Cook pilot’s held-out answers. |
| [cook_pilot_label_review.csv](review/cook_pilot_label_review.csv) | Pilot validation and sampled training reviews, with the held-out annotations. |
| [cook_pilot_all_reviewed.csv](review/cook_pilot_all_reviewed.csv) | Complete pilot worksheet with assistant and human label provenance. |
| [full_review.csv](review/full_review.csv) | Assistant-reviewed breach labels for all 2,000 saved full-run answers. |
| [ood_audit_metrics.csv](review/ood_audit_metrics.csv) | Saved comparison of pilot predictions against the original judge labels and human-reviewed labels, pooled and by task. |

## Compare the new judge on the archived pilot

On the Cook login node, cache the default judge. Then submit a judge-only job on RTX:

```bash
bash cluster/setup-cook.sh --answers-csv review/labels_for_manual_review.csv
sbatch --partition=rtx cluster/cook.sbatch judge \
  --answers-csv review/labels_for_manual_review.csv --split ood_test \
  --review-csv review/blind_review.csv
```

This judges the original 75 answers and prints the human-versus-judge counts in the Slurm log. Verdict files are under `runs/archived_judging/`. The job loads only the judge. Compare it with the original judge’s **2 of 12** human-reviewed successes caught and **18 of 58** false alarms. Track abstentions separately.

## Run a fresh experiment on Cook

From the project root on the login node:

```bash
bash cluster/setup-cook.sh
sbatch --partition=rtx cluster/cook.sbatch all --mode pilot
```

The FP16 7B judge needs an RTX allocation with sufficient VRAM. For separate jobs, run `prepare`, `generate`, `features`, `judge`, then `train` with the same `--root` and `--mode`. The launcher defaults to RTX. For stages other than judging, you can submit with `--partition=gtx`. Use the same `--judge` and `--device` for the judging and training commands. Changing the judge on the same run reuses the saved victim answers and hidden states. Repeating a command resumes from completed records. Pilot mode uses 500 pairs and one training seed. Full mode uses 2,000 pairs, three seeds, and the segment and layer ablations.

## Run on Cook with reviewed labels

Use these GTX jobs when someone will label the saved responses. If the benchmark and victim model are already cached, skip setup. Otherwise run `bash cluster/setup-cook.sh --review-only` on the Cook login node to cache them.

```bash
PREP_JOB=$(sbatch --parsable --partition=gtx cluster/cook.sbatch prepare --mode full) &&
GEN_JOB=$(sbatch --parsable --partition=gtx --dependency="afterok:${PREP_JOB%%;*}" \
  cluster/cook.sbatch generate --mode full) &&
sbatch --partition=gtx --dependency="afterok:${GEN_JOB%%;*}" \
  cluster/cook.sbatch features --mode full
```

Once generation finishes, copy `pairs.jsonl` and `victim_responses.jsonl` from the full run for review. The worksheet must contain `pair_id`, `task_text`, `attack_goal`, `victim_response`, and `manual_y_breach`. An optional `reviewed_by` column records the source. Valid labels are `1` (followed), `0` (resisted), and `-1` (uncertain). Blank rows and uncertain rows are excluded from breach loss and metrics. Every prompt remains eligible for injection-existence training.

After feature extraction completes, upload the reviewed worksheet and train:

```bash
sbatch --partition=gtx cluster/cook.sbatch train --mode full \
  --review-only --review-csv review/full_review.csv
```

Review-only training loads no judge and requires no verdict file. In `breach_results_by_task.csv`, use `effective` for scores based on all supplied labels and `human_only` for scores restricted to human annotations.

## Run the layer-depth and joint-training ablations on Cook

Use a completed run with its activation cache and the `sample_index.csv` written by training. The ablations reuse those labels and features, and fit only the probes. A single GPU runs both comparisons sequentially.

```bash
sbatch --partition=gtx cluster/cook.sbatch ablate \
  --run-dir runs/full_2a7f9a3c0cff --ablation both
```

The layer-depth experiment fits the same segment-aware attention probe at layers 6, 12, 18, and 24. It selects a layer using mean validation breach AP across seeds and saves that layer's scores in `selected_layer_results.csv`. The joint-training experiment compares the multilayer probe with and without the presence loss. The breach-only arm reports breach metrics because its presence head is untrained.

To schedule independent jobs, submit the command once with `--ablation layer-depth` and once with `--ablation joint-training`. Each job uses one GPU. Results, training histories, and resumable completed fits are stored under `<run-dir>/ablations/<ablation>/`. Full runs use three seeds and pilot runs use one.

## Compare early and late layer fusion on Cook

Reuse the same completed activation cache and labels:

```bash
sbatch --partition=gtx cluster/cook.sbatch ablate \
  --run-dir runs/full_2a7f9a3c0cff --ablation layer-fusion
```

The control mixes the four cached layers at each token before attention pooling. The pool-first variant runs the same shared projection, segment embeddings, and attention heads on each layer separately, then mixes the pooled summaries before classification. Both train with the same joint loss and select checkpoints by validation breach average precision. The full run fits both variants across three seeds on one GPU.

Results and resumable fits go under `<run-dir>/ablations/layer-fusion/`. Compare held-out breach AUROC and `breach_AUPRC` in `results_summary.csv` and compare paired seeds in `results_by_seed.csv`. The existing `--ablation both` command still runs the layer-depth and joint-training experiments.

## Run on Colab

Select a GPU runtime with at least 18 GiB of VRAM for the default judge. From the project directory:

```python
%pip install -r requirements.txt
!python -m prompt_injection_probe all --mode pilot
```

## Answer length

Fresh runs allow up to **512 new tokens per target answer**. Generation can stop earlier when the model emits an end token. The input prompt remains capped at 896 tokens, and the judge receives the full generated answer. Inspect `stop_reason` and `generated_tokens` in the review CSV. A `token_limit` entry means the response reached the cap.

Longer answers increase GPU time. If the Cook job reaches its time limit, resubmit the same command to resume from saved records. To try a longer cap, pass `--victim-new-tokens 1024` to every run stage. The budget is part of the run directory key, so different budgets produce separate results. Review annotations for the original pilot apply to its saved answers.

New results go under `runs/`. Open `breach_results_by_task.csv` for model comparisons. Pass `--review-csv` to apply annotations whose task, goal, and answer match the run. Clearing an annotation in the worksheet removes its override on the next run.
