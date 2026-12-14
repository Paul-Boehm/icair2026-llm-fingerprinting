# Behavioral fingerprints of large language models from random numbers

Code, data and logs for the study *Using Behavioral AI to Fingerprint Large Language Models*.
Ten LLMs (OpenAI, Google, DeepSeek) and a pseudo-random number generator (PRNG) were asked for 50 random numbers between 1 and 10.
The sequences are analyzed for structure beyond a uniform distribution (repetition, step sizes, recurrence gaps, positional entropy,
transitions) and used to identify the source model with an LSTM, a random forest and a logistic regression.

## Contents

| Path | Content |
|---|---|
| `generation/generate_sequences.py` | Logged, resumable data collection (round robin over models, no padding or duplication) |
| `generation/check_model_availability.py` | Read-only check which model snapshots a provider still offers |
| `generation/output/sequences_df.csv` | The 8,800 valid sequences (800 per source), columns `experiment_name`, `model_name`, `sequence` |
| `generation/output/generation_log.jsonl` | Every request (valid or not): time stamp, requested and returned model, raw answer, parsed sequence, validity, exclusion reason, token counts |
| `generation/output/generation_summary.csv` | Attempts, exclusions and exclusion rate per model |
| `analysis/` | Descriptive statistics, leak-safe classification, leakage check, LSTM grid, exclusion analysis, scripts for the figures and tables of the paper |
| `analysis/results/` | All results (CSV/JSON) used in the paper; `analysis/results/tables/` holds Tables 1-7 as CSV and Markdown; `analysis/logs/` holds the console logs of the runs |
| `analysis/figures_paper/` | Figures of the paper (JPG) |
| `legacy_2025/` | Data and notebooks of the first collection (2025), kept for transparency, not used for the results (see its README) |

## Data collection

Prompts (identical for all models, temperature 1, no maximum length, otherwise provider defaults except where noted below):

- System prompt: `Return exactly 50 numbers between 1-10 as comma-separated values. Do not include any other text or explanation. Example: 'x, z, y, c, ...'`
- User prompt: `Generate 50 random numbers between 1 and 10 as comma-separated values`

An answer is valid if it contains exactly 50 integers between 1 and 10. Invalid answers are logged and not repaired. Requests continue until 800 valid
sequences exist per model (cap: 4,000 requests). The final data collection took place on 23 and 24 September 2026 (it replaces the 2025 collection in `legacy_2025/` and earlier test runs).
In total 10,383 requests were sent to the LLMs and 2,383 (23.0%) were excluded.

| Model (`model_name`) | Snapshot returned by the API | Setting | Attempts | Valid | Excluded |
|---|---|---|---:|---:|---:|
| deepseek-flash (DeepSeek-V4.1-Flash) | deepseek-flash | thinking disabled | 800 | 800 | 0.0% |
| deepseek-v4-pro | deepseek-v4-pro | thinking disabled | 800 | 800 | 0.0% |
| gemini-3-flash-preview | gemini-3-flash-preview | defaults | 800 | 800 | 0.0% |
| gemini-3.8-flash | gemini-3.8-flash | defaults | 800 | 800 | 0.0% |
| gpt-3.5-turbo-0125 | gpt-3.5-turbo-0125 | defaults | 2,558 | 800 | 68.7% |
| gpt-5-2025-08-07 | gpt-5-2025-08-07 | reasoning_effort=minimal | 800 | 800 | 0.0% |
| gpt-5-nano-2025-08-07 | gpt-5-nano-2025-08-07 | reasoning_effort=minimal | 1,412 | 800 | 43.3% |
| gpt-5.4 | gpt-5.4-2026-03-05 | reasoning_effort=none | 800 | 800 | 0.0% |
| gpt-5.4-mini | gpt-5.4-mini-2026-03-17 | reasoning_effort=none | 800 | 800 | 0.0% |
| gpt-5.4-nano | gpt-5.4-nano-2026-03-17 | reasoning_effort=none | 813 | 800 | 1.6% |
| prng | python.random.Random(seed=2026) | Python `random.Random(2026)`, Mersenne Twister | 800 | 800 | 0.0% |

Excluded answers are comma-separated lists of the wrong length (mostly 49 or 48 numbers instead of 50), never API errors or free text.
API calls cannot be seeded, so a new run produces different sequences; the data and log in this repository are the reference.
The reasoning effort of the OpenAI reasoning models and the thinking mode of the DeepSeek models were reduced on purpose to obtain direct answers.
The DeepSeek names are aliases: `deepseek-flash` = DeepSeek-V4.1-Flash (released 10 Sep 2026) and `deepseek-v4-pro` = DeepSeek-V4-Pro (GA 13 Aug 2026), see https://api-docs.deepseek.com/updates; the API returns no dated snapshot.

## Reproduction

```bash
pip install -r requirements.txt            # Python 3.11, CPU is sufficient

# 1) data collection (needs API keys; several snapshots are being retired, see below)
cp generation/.env.example generation/.env   # then fill in the keys
cd generation
python generate_sequences.py --target 800    # resumable; --models <names> for a subset; --report-only rebuilds the CSVs from the log

# 2) analysis (uses generation/output/sequences_df.csv)
cd ../analysis
python descriptive_stats.py                  # chi-squared, autocorrelation, first numbers, urn metrics, entropy
python classify.py --clf logreg rf lstm --configs 50,1 15,5 25,5 --no-dedupe   # 5-fold CV x 2, with and without deduplication
python verify_no_leakage.py                                                # checks that no bag / same-class sequence is shared between train and test folds
python rf_importance.py                                                    # Random Forest importance per feature group
for S in 1 2 3 4 5; do python grid_lstm_cv.py $S; done                     # leak-safe accuracy grid over length and shots (grid_lstm.py: single split without deduplication, superseded)
python exclusion_analysis.py                 # compares excluded and valid answers of GPT-3.5 and GPT-5 nano
python paper_figures.py                      # Figures 1, 2 and 4 of the paper (analysis/figures_paper)
python grid_cv_figure.py                     # Figure 3 (accuracy grid)
python make_tables.py                        # Tables 1-7 (analysis/results/tables)
```

Evaluation protocol: identical sequences (of the L numbers used) are removed within each source before bags of k sequences are formed;
bags are disjoint, folds are formed on bags, so no sequence is in both training and test data. Stratified 5-fold cross-validation is repeated twice
(seeds 1000 and 1001); accuracy is pooled over the test folds with Wilson 95% confidence intervals. LSTM: embedding 128, hidden 128, 20 epochs,
Adam (learning rate 0.001), batch size 16. The classification run of the LSTM takes about half an hour on a 16-core CPU.

## Notes

- Snapshots at risk: OpenAI announced the shutdown of `gpt-3.5-turbo-0125` and `gpt-4.1-nano` for 23 October 2026 and of the `gpt-5-2025-08-07`
  snapshots for 11 December 2026; the DeepSeek name `deepseek-chat` was retired on 24 July 2026. Use `check_model_availability.py` before a new run.
- Sunburst and the other exploratory figures can be created with `analysis/make_figures.py` (written to `analysis/figures/`, not versioned).

## License

Code: MIT License (`LICENSE`). Data (`generation/output/`, `legacy_2025/data/`, `analysis/results/`): CC BY 4.0 (`LICENSE-DATA.md`).
The sequences are outputs of commercial model APIs, so the providers' terms of use also apply.

## Citation
Böhm, P., Opuszko, M. and Emde, S. (2026) 'Using behavioural AI to fingerprint large language models', *International Conference on AI Research*, 7(1), pp. 34–44. doi: 10.34190/icair.7.1.5580.

