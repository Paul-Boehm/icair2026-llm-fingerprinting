# Legacy data: first collection (2025)

This folder keeps the material of the first version of the study unchanged, for transparency. It is **not** used for any result of the revised paper.

- Models: DeepSeek-V3, DeepSeek-V3.2-Exp, Gemini 2.5 Flash Preview (05-20), Gemini 2.5 Flash, GPT-3.5 Turbo (0125), GPT-4.1, GPT-4.1 mini, GPT-4.1 nano, GPT-5, GPT-5 nano and a PRNG, 800 sequences of 50 numbers each.
- Three of these model versions can no longer be queried (the DeepSeek name `deepseek-chat` was retired on 24 July 2026, the Gemini 2.5 Flash preview snapshot is no longer listed).
- Known limitations of this collection: failed requests were not logged; per-model counts were filled up to 800 by sampling with replacement where fewer valid sequences existed, so `data/sequences_df.csv` contains exact duplicates (for example only 228 distinct sequences among the 800 DeepSeek-V3 rows); the 96% accuracy reported for it came from a single split with a hyperparameter search that was steered towards that value. For these reasons the data collection and the evaluation were repeated (see the top-level README).
- The original README is kept as `README_original.md`.
