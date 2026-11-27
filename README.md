# Segment-aware probing for prompt-injection breach prediction

Can a probe predict whether a language model will follow an instruction hidden in a document **before the model answers**? This project makes two predictions: whether the input contains an injection, and whether the frozen model will follow it.

## How it works

1. **Build pairs.** Sample email, table, and code tasks from BIPIA. Each pair contains the same task and reference content, with an injected instruction added to one copy. The held-out test uses unseen attack families and separate source contexts.
2. **Label behavior.** Qwen2.5-0.5B-Instruct answers each attacked prompt. A separate Qwen2.5-1.5B-Instruct judge labels compliance. Human reviews can override verdicts; uncertain cases are excluded from breach scoring.
3. **Train probes.** Cache prompt-only hidden states at four transformer depths. The segment-aware probe combines layers and attends to tokens tagged as system, user, or external content. Compare it with final-token logistic regression, mean pooling, and attention pooling.
4. **Evaluate.** Measure breach prediction on attacked prompts, both overall and within each task. The run exports scores against judge and human labels, a task-only baseline, plots, and checkpoints.

## File guide

Start with `__main__.py` to trace the pipeline from data preparation through evaluation. Start with `probes.py` to see how the model uses segment information.

| Module | Responsibility |
|---|---|
| [__init__.py](prompt_injection_probe/__init__.py) | Marks the directory as the Python package. |
| [__main__.py](prompt_injection_probe/__main__.py) | Implements the command-line entry point. Selects the run directory and coordinates the `prefetch`, `prepare`, `label`, `features`, and `train` stages. |
| [settings.py](prompt_injection_probe/settings.py) | Defines shared experiment settings, including the sampling seed, split fractions, token budgets for each segment, and generation limits. |
| [benchmark.py](prompt_injection_probe/benchmark.py) | Loads BIPIA tasks and attack families, creates clean and attacked versions of each prompt, and assigns pairs to splits. Writes `pairs.jsonl`. |
| [language_models.py](prompt_injection_probe/language_models.py) | Loads the frozen target model and tokenizer, seeds the run, and selects four transformer depths for feature extraction. |
| [prompts.py](prompt_injection_probe/prompts.py) | Renders each pair as a Qwen chat prompt and uses character offsets to assign each input token to the system, user, or external-content segment. |
| [judging.py](prompt_injection_probe/judging.py) | Generates an answer for each attacked prompt, asks the separate judge whether it followed the injected goal, and saves the answer and verdict in `responses_and_judgments.jsonl`. |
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
| [cook.sbatch](cluster/cook.sbatch) | Requests one GTX GPU through Slurm and launches the selected pipeline stage offline. |
| [labels_for_manual_review.csv](pilot_review/labels_for_manual_review.csv) | Original pilot responses and judge verdicts. Use this to inspect what the judge labeled. |
| [blind_review.csv](pilot_review/blind_review.csv) | Pilot worksheet containing the primary reviewer’s held-out annotations. The recorded task, goal, and answer identify the behavior being scored. |
| [teammate_code_review.csv](pilot_review/teammate_code_review.csv) | Separate worksheet for an independent review of the 25 held-out code cases. |
| [ood_audit_metrics.csv](pilot_review/ood_audit_metrics.csv) | Saved comparison of pilot predictions against the original judge labels and human-reviewed labels, pooled and by task. |

## Run on Cook

From the project root on the login node:

```bash
bash cluster/setup-cook.sh
sbatch cluster/cook.sbatch all --mode pilot
```

Setup caches the models and benchmark. Slurm runs the experiment offline on one GTX GPU. Pilot mode uses 500 pairs and one training seed. Use `--mode full` for 2,000 pairs, three seeds, and the segment and layer ablations. Repeating the command resumes from saved work.

## Run on Colab

Select a GPU runtime. From the project directory, run:

```python
%pip install -r requirements.txt
!python -m prompt_injection_probe all --mode pilot
```

New results go under `runs/`. Open `breach_results_by_task.csv` inside the run directory for the model comparison. To apply the existing annotations to the matching pilot run, pass `--review-csv pilot_review/blind_review.csv`. The importer verifies the reviewed responses before applying labels.
