# BLiMP adjunct-island SLOR experiment

This project uses the supplied `adjunct_island.jsonl` (1,000 matched pairs) and its deterministic adjunct-fronted version to compare SLOR for the original `sentence_good` and `sentence_bad` labels. It evaluates GPT-2 small (124M), GPT-2 medium (355M), and Pythia-410M (standard, non-deduped, final `main` checkpoint). No training is performed. Model log probabilities, statistical results, and figures are generated when you run the analysis; no empirical results are prefilled.

## 1. HPC setup

The commands below assume a Linux cluster with Slurm and Python 3.10–3.12. Run from the project directory. Change Python/CUDA modules, partition, account, QoS, GPU resource syntax, memory and time to suit your cluster. A single GPU is sufficient in typical configurations; the models are loaded one at a time. The supplied job requests 16 GB host RAM and one GPU, with a two-hour wall-time request (not a runtime estimate).

On a login or other internet-enabled node **where installing packages and downloading models is permitted**:

```bash
# module load python/3.11  # example only; use your cluster's module names
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# If needed, install the appropriate CUDA-enabled PyTorch wheel first using
# your cluster's guidance or https://pytorch.org/get-started/locally/ .
python -m pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"
export NLTK_DATA="$PWD/.cache/nltk_data"
python prefetch.py
python -m unittest discover -s tests -v
python -m pip freeze > environment-lock.txt
```

`prefetch.py` caches the three models/tokenizers and the Brown corpus. Allow several GB of shared storage for weights, the venv and pip caches. Set both cache variables to a shared scratch filesystem instead if appropriate; export the same values when submitting the job. If compute nodes lack internet access, the batch job uses these cached files and offline flags. If the cluster has no internet anywhere, transfer a compatible environment and the model/NLTK caches from an internet-enabled machine, following HPC policy. Do not copy a venv across different OS/Python installations blindly.

## 2. Submit the experiment

```bash
# Optional small smoke test, on a GPU allocation (not the login node):
sbatch run_slurm.sh --limit 10 --output-dir smoke_results
# Full run, all 1,000 pairs in both conditions, all three models:
sbatch run_slurm.sh
```

Use `squeue -u "$USER"` and `slor-<jobid>.out` to monitor the job. The script requests CUDA and fails explicitly if it is unavailable. If GPU memory runs out, pass `--batch-size 4` or `--batch-size 1`. By default the model and scoring use float32; optionally pass `--dtype bfloat16` on a supporting GPU, but use the same dtype throughout the experiment.

On a GPU workstation or an already allocated interactive compute node:

```bash
python analyze.py --device cuda --local-files-only
```

For CPU testing:

```bash
python analyze.py --device cpu --limit 10 --output-dir cpu_smoke --local-files-only
```

To run one model at a time (sequentially, with identical settings and the same output directory) and combine later:

```bash
python analyze.py --device cuda --models gpt2-small --local-files-only
python analyze.py --device cuda --models gpt2-medium --local-files-only
python analyze.py --device cuda --models pythia-410m --local-files-only
python analyze.py --aggregate-only
```

The individual model CSVs persist after each successful model run. Aggregation checks input and baseline hashes, model names, number of pairs and precision. Use `--aggregate-only` to recreate the plots/tables without loading models. Avoid concurrent runs writing to the same output directory. For cluster-specific instructions, see `python analyze.py --help`.

## 3. Dataset transformation

The original and transformed data are in `data/`. The transformed file is a standard JSON array, not JSONL. To regenerate it:

```bash
python transform.py
```

For each pair, the original good question is `WH MATRIX ADJUNCT_HEAD OBJECT?`; the original bad question is `WH MATRIX OBJECT ADJUNCT_HEAD?`. The code finds a unique split by checking exact word-sequence equality against the paired bad sentence. It recognizes after, before, while, and without. It then moves the adjunct portion to immediately after the wh-word, inserting two commas and leaving the matrix clause in place. The object is moved with the adjunct only for the good sentence. This preserves all original words, pair IDs, labels and other metadata. It is designed for this particular BLiMP template family, not arbitrary English sentences. Every one of the supplied 1,000 pairs passed the exact split and word-preservation checks.

Example (pairID 0):

| Label | Original | Fronted |
|---|---|---|
| good | Who should Derek hug after shocking Richard? | Who, after shocking Richard, should Derek hug? |
| bad | Who should Derek hug Richard after shocking? | Who, after shocking, should Derek hug Richard? |

The labels and BLiMP metadata refer to the original dataset; they are inherited experimental condition labels after fronting, not independent human acceptability judgments of the transformed sentences. The analysis also writes a copy of the transformed data in the output directory (full dataset even for a limited smoke test).

## 4. SLOR definition and methodological choices

For each sentence `s` with `N` words:

```
SLOR(s) = [log P_LM(s | BOS) - log P_uni(s)] / N
log P_uni(s) = sum_i log P_uni(w_i)
log P_LM(s | BOS) = sum_j log P_LM(t_j | BOS, t_1, ..., t_(j-1))
```

* All logs are natural logs. Higher SLOR means greater probability relative to the unigram baseline.
* The LM sees the complete original or fronted string, including case, spaces, punctuation and the question mark. For its own tokenizer, each text token is scored from the preceding tokens. A model-specific BOS token (or EOS if no BOS exists) is explicitly prepended so that the first text token is scored too. No terminal EOS probability is added. Right padding is masked and excluded from the sum. No sentence is truncated. Log-softmax is evaluated in float32.
* The unigram model and denominator use **words**, not model subword tokens. The regex is case-folded, includes alphanumeric words and internal apostrophes/hyphens, and ignores punctuation. These choices mean that fronting's added commas affect the LM score but not the word count or unigram probability. This convention is intentional; if you want to isolate word order from punctuation, consider an additional no-comma control condition.
* By default, unigram frequencies are estimated on the independent NLTK Brown corpus (all categories; its word tokens are joined and normalized using the same regex). This is an external reference distribution, not a reconstruction of any model's pretraining corpus. Brown is relatively small and historical, so rare words and names may be unseen. Add-one smoothing (configurable `--alpha`) gives all out-of-vocabulary words the probability of one shared UNK bucket: `P(w)=(count(w)+alpha)/(total_words+alpha*(V+1))`, where `V` is the observed word vocabulary size and unseen words have count zero. `oov_count` is saved for every sentence. This is a normalized distribution over observed words and one UNK category, not separate probabilities for each possible unknown spelling.
* To replace Brown with another reference corpus (e.g. a large English Wikipedia or news text sample), supply a plain UTF-8 text file, one or more sentences per line:

```bash
python analyze.py --device cuda --local-files-only \
  --unigram-corpus /path/to/reference_corpus.txt --output-dir custom_results
```

Use the same external corpus and smoothing in every model and condition. Do not use the evaluation set itself as the unigram reference unless that is a deliberate alternative analysis. The exact unigram counts, smoothing, input hash, model revision, software versions, dtype and device are saved for reproducibility. The default revision is `main` (resolved model commit is logged); `--revision` can pin a checkpoint in a single-model run if cached. For fully reproducible reruns retain your caches, `environment-lock.txt` and output metadata.

### Important property of this dataset

Within each original pair, and across the fronted version, the four sentences have the same normalized word multiset and word count. Therefore the unigram term cancels in each paired good-minus-bad SLOR difference. For example:

```
SLOR(good) - SLOR(bad) = [log P_LM(good) - log P_LM(bad)] / N
```

The choice of unigram corpus changes absolute SLOR values but not the paired differences (up to floating-point rounding) under these conventions. This is asserted in the analysis. Fronting changes the context and inserts commas, so the model's score may change.

## 5. Statistical analysis

The observation unit is the matched BLiMP pair, not a separately pooled good or bad sentence. For each model and each condition, the script computes a two-sided paired t-test of good vs. bad SLOR over all pairs (equivalently a one-sample t-test on their differences). It reports the means, SD, SEM, paired mean difference, its unadjusted 95% t confidence interval, t statistic, degrees of freedom, raw p-value, Holm-adjusted p-value for the six primary tests, Cohen's dz, fraction of pairs with a positive good-minus-bad difference, and ties. The significance threshold is adjusted p < .05. A negative difference means the model prefers the inherited bad label on average.

As an additional analysis, it directly tests whether fronting changes the good-minus-bad gap within each pair: `(fronted_good - fronted_bad) - (original_good - original_bad)`. These three interaction contrasts have a separate Holm adjustment family. This is preferable to concluding that a change occurred merely because one condition is significant and the other is not. If only a subset of models is run/aggregated, Holm correction is over that subset; use all three for the intended six-test analysis.

The paired t-test assumes approximately independent pair-level differences and a sampling distribution of the mean that is reasonably normal. BLiMP items are generated from templates and may reuse words/structures; the reported tests are item-level inference conditional on these stimuli and are not evidence of model-population or broad linguistic generalization. Three individual pretrained checkpoints are evaluated, not multiple independent training runs. A template- or lexical-cluster-aware analysis may be appropriate if your research claim requires broader generalization.

## 6. Outputs

All files are written to `results/` unless `--output-dir` is supplied.

| File | Contents |
|---|---|
| `adjunct_island_fronted.json` | Full transformed dataset |
| `unigram_counts.json` | Corpus word counts and smoothing |
| `scores_<model>.csv` | 4,000 rows per model for a full run |
| `metadata_<model>.json` | Model revision, settings and provenance |
| `sentence_scores.csv` | 12,000 total rows (3 models × 2 conditions × 1,000 pairs × 2 labels) |
| `summary_means.csv` | Mean, SD, SEM and 95% CI for each model × condition × label |
| `paired_tests.csv` | Six primary tests, effect sizes, CIs, Holm correction |
| `fronting_interaction_tests.csv` | Three tests of the change in preference |
| `slor_original.png` / `.pdf` | Grouped mean SLOR bar chart for original sentences |
| `slor_fronted.png` / `.pdf` | Grouped mean SLOR bar chart for fronted sentences, same y scale |
| `paired_differences.png` / `.pdf` | Direct visualization of good-minus-bad contrasts and their uncertainty |

Bar-chart error bars are ordinary 95% t confidence intervals on each group mean; overlapping bars do not determine paired-test significance. The paired-difference figure shows the unadjusted 95% CIs for paired effects. Consult the Holm-adjusted p-values for significance. Plots use a noninteractive Matplotlib backend and do not require a display server.

## 7. Testing and model references

Run `python -m unittest discover -s tests -v`. Tests validate all 1,000 transformations, the unigram math, shifted token log-probabilities with padding, paired statistics against SciPy, correction, and chart generation using synthetic test scores. These are not empirical model results. The build environment used to prepare this package did not have Transformers or the pretrained weights, so full model inference was not run there. Run the small HPC smoke test before the full experiment.

Hugging Face repositories:
- https://huggingface.co/openai-community/gpt2
- https://huggingface.co/openai-community/gpt2-medium
- https://huggingface.co/EleutherAI/pythia-410m
