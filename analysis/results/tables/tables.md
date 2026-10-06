## table1_models

| Model | Release | Setting | Attempts | Excl_pct | chi2 | p |
|---|---|---|---|---|---|---|
| gpt-3.5-turbo-0125 | Jan 25, 2024 | default | 2558 | 68.7 | 96.29 | <0.001 |
| gpt-5-nano-2025-08-07 | Aug 7, 2025 | reasoning minimal | 1412 | 43.3 | 7.05 | 0.632 |
| PRNG | - | seed 2026 | 800 | 0.0 | 6.38 | 0.701 |
| gemini-3.8-flash | Sep 2, 2026 | default | 800 | 0.0 | 0.14 | 1.0 |
| deepseek-v4.1-flash | Sep 10, 2026 | thinking off | 800 | 0.0 | 0.09 | 1.0 |
| gpt-5.4-nano | Mar 17, 2026 | reasoning none | 813 | 1.6 | 0.03 | 1.0 |
| deepseek-v4-pro | Aug 13, 2026 | thinking off | 800 | 0.0 | 0.03 | 1.0 |
| gemini-3-flash-preview | Dec 17, 2025 | default | 800 | 0.0 | 0.02 | 1.0 |
| gpt-5-2025-08-07 | Aug 7, 2025 | reasoning minimal | 800 | 0.0 | 0.02 | 1.0 |
| gpt-5.4 | Mar 5, 2026 | reasoning none | 800 | 0.0 | 0.0 | 1.0 |
| gpt-5.4-mini | Mar 17, 2026 | reasoning none | 800 | 0.0 | 0.0 | 1.0 |

## table2_autocorrelation

| Model | Median_rho1 | Fraction_significant |
|---|---|---|
| deepseek-v4.1-flash | -0.56 | 0.99 |
| deepseek-v4-pro | -0.5 | 0.91 |
| gpt-5.4 | -0.5 | 0.98 |
| gemini-3-flash-preview | -0.47 | 0.93 |
| gpt-5.4-nano | -0.47 | 0.97 |
| gpt-5.4-mini | -0.45 | 0.93 |
| gpt-5-2025-08-07 | -0.45 | 0.9 |
| gpt-5-nano-2025-08-07 | -0.45 | 0.85 |
| gemini-3.8-flash | -0.43 | 0.93 |
| gpt-3.5-turbo-0125 | -0.12 | 0.19 |
| PRNG | -0.02 | 0.04 |

## table3_first_number

| Model | Pref_number | Freq | Second_number | Second_freq | Seq_mean |
|---|---|---|---|---|---|
| gpt-5.4-mini | 7 | 99.50% | 8 | 0.50% | 5.5 |
| gpt-5.4-nano | 7 | 76.63% | 3 | 12.38% | 5.5 |
| gemini-3.8-flash | 7 | 75.25% | 4 | 23.50% | 5.5 |
| deepseek-v4-pro | 7 | 51.63% | 4 | 17.63% | 5.5 |
| gpt-5-nano-2025-08-07 | 7 | 51.25% | 3 | 45.38% | 5.48 |
| gemini-3-flash-preview | 7 | 48.50% | 4 | 23.00% | 5.5 |
| deepseek-v4.1-flash | 7 | 42.38% | 3 | 14.88% | 5.5 |
| gpt-5.4 | 7 | 37.75% | 8 | 14.38% | 5.5 |
| gpt-5-2025-08-07 | 7 | 24.50% | 6 | 20.25% | 5.5 |
| gpt-3.5-turbo-0125 | 7 | 14.88% | 8 | 14.38% | 5.54 |
| PRNG | - | uniform | - | uniform | 5.48 |

## table4_urn_model

| Model | Unique_first10_pct | Unique_next10_pct | Steps_to_full_set |
|---|---|---|---|
| gpt-5.4 | 100.0 | 100.0 | 10.0 |
| gpt-5.4-mini | 100.0 | 99.88 | 10.0 |
| gpt-5.4-nano | 100.0 | 98.75 | 10.0 |
| gemini-3.8-flash | 99.88 | 98.63 | 10.0 |
| gpt-5-2025-08-07 | 99.75 | 99.63 | 10.0 |
| gemini-3-flash-preview | 99.75 | 99.0 | 10.01 |
| deepseek-v4-pro | 99.63 | 98.5 | 10.0 |
| deepseek-v4.1-flash | 98.75 | 98.75 | 10.11 |
| gpt-5-nano-2025-08-07 | 97.88 | 98.38 | 10.03 |
| gpt-3.5-turbo-0125 | 17.25 | 17.13 | 17.06 |
| PRNG | 0.0 | 0.0 | 27.74 |

## table5_baselines

| Configuration | Logistic_Reg | Random_Forest | LSTM |
|---|---|---|---|
| Single-shot, L = 50 | 0.806 | 0.826 | 0.814 |
| Five-shot, L = 15 | 0.937 | 0.944 | 0.955 |
| Five-shot, L = 25 | 0.972 | 0.967 | 0.972 |

## table6_rf_importance

| Feature_group | Single_shot_L50 | Five_shot_L25 |
|---|---|---|
| Ordered adjacent-pair frequencies | 0.563 | 0.363 |
| First ten numbers | 0.326 | 0.391 |
| Number frequencies | 0.056 | 0.159 |
| Mean recurrence gap | 0.037 | 0.059 |
| Immediate repetition coefficient | 0.018 | 0.029 |

## table7_lstm_per_class

| Model | Single_prec | Single_rec | Single_f1 | Five_prec | Five_rec | Five_f1 |
|---|---|---|---|---|---|---|
| deepseek-v4-pro | 0.65 | 0.66 | 0.66 | 0.97 | 0.97 | 0.97 |
| deepseek-v4.1-flash | 0.7 | 0.63 | 0.66 | 0.96 | 0.97 | 0.97 |
| gemini-3-flash-preview | 0.86 | 0.83 | 0.85 | 0.99 | 0.99 | 0.99 |
| gemini-3.8-flash | 0.86 | 0.92 | 0.89 | 0.99 | 0.99 | 0.99 |
| gpt-3.5-turbo-0125 | 0.73 | 0.69 | 0.71 | 0.9 | 0.95 | 0.93 |
| gpt-5-2025-08-07 | 0.81 | 0.78 | 0.8 | 0.99 | 0.99 | 0.99 |
| gpt-5-nano-2025-08-07 | 0.95 | 0.94 | 0.94 | 1.0 | 1.0 | 1.0 |
| gpt-5.4 | 0.83 | 0.88 | 0.85 | 0.99 | 0.96 | 0.97 |
| gpt-5.4-mini | 0.92 | 0.95 | 0.94 | 1.0 | 0.98 | 0.99 |
| gpt-5.4-nano | 0.86 | 0.88 | 0.87 | 0.99 | 1.0 | 0.99 |
| PRNG | 0.77 | 0.79 | 0.78 | 0.95 | 0.91 | 0.93 |

