# Comparison report: LLM team vs encoder team

Generated 2026-12-16 08:15 UTC. Target: label_1. Test posts: 3756 (unanimous subset: 2436). Seeds [42, 43, 44]. Bootstrap resamples: 10000 (paired).

## 1. Decision

**No significant difference** (the CI includes 0 on the full test set or on the unanimous subset, or the signs disagree). Pre-registered tie-break: **ENCODER** goes forward (lower inference latency per post (bs 1)).

| variant | eval set | LLM macro-F1 | Encoder macro-F1 | difference (LLM - encoder) | 95% CI | excludes 0 |
| --- | --- | --- | --- | --- | --- | --- |
| notok | full | 0.790 +/- 0.003 | 0.788 +/- 0.010 | +0.002 | [-0.009, +0.013] | no |
| notok | unanimous | 0.873 +/- 0.005 | 0.881 +/- 0.014 | -0.008 | [-0.022, +0.005] | no |
| tok | full | 0.792 +/- 0.002 | 0.797 +/- 0.002 | -0.005 | [-0.016, +0.006] | no |
| tok | unanimous | 0.876 +/- 0.002 | 0.895 +/- 0.004 | -0.019 | [-0.032, -0.007] | yes |

Headline rows are the `notok` variant. `tok` is reported next to it.

## 2. Nomination check (from git history)

- llm: OK: first NOMINATE commit 2026-11-06 10:43 UTC; final predictions first committed 2026-11-16 10:02 UTC
- encoder: OK: first NOMINATE commit 2026-11-06 10:43 UTC; final predictions first committed 2026-12-08 13:17 UTC

## 3. Supporting metrics (mean +/- std over 3 seeds, full test set)

| system | variant | macro_f1 | pos_f1 | precision | recall | accuracy | auroc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm | notok | 0.790 +/- 0.003 | 0.705 +/- 0.004 | 0.716 +/- 0.008 | 0.694 +/- 0.004 | 0.825 +/- 0.003 | 0.885 +/- 0.001 | 0.787 +/- 0.007 |
| llm | tok | 0.792 +/- 0.002 | 0.707 +/- 0.001 | 0.717 +/- 0.009 | 0.698 +/- 0.006 | 0.826 +/- 0.003 | 0.888 +/- 0.002 | 0.795 +/- 0.005 |
| encoder | notok | 0.788 +/- 0.010 | 0.707 +/- 0.013 | 0.688 +/- 0.020 | 0.727 +/- 0.011 | 0.819 +/- 0.010 | 0.882 +/- 0.007 | 0.783 +/- 0.017 |
| encoder | tok | 0.797 +/- 0.002 | 0.714 +/- 0.006 | 0.729 +/- 0.026 | 0.701 +/- 0.035 | 0.831 +/- 0.004 | 0.890 +/- 0.001 | 0.804 +/- 0.003 |
| majority_per_language | notok | 0.412 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.700 +/- 0.000 | n/a | n/a |
| tfidf_logreg | notok | 0.757 +/- 0.000 | 0.667 +/- 0.000 | 0.634 +/- 0.000 | 0.704 +/- 0.000 | 0.789 +/- 0.000 | 0.858 +/- 0.000 | 0.748 +/- 0.000 |

## 4. Macro-F1 by language and by label agreement (notok)

| system | en | hi | ta | unanimous | 2-vs-1 |
| --- | --- | --- | --- | --- | --- |
| llm | 0.760 +/- 0.008 | 0.733 +/- 0.007 | 0.819 +/- 0.002 | 0.873 +/- 0.005 | 0.660 +/- 0.007 |
| encoder | 0.745 +/- 0.016 | 0.748 +/- 0.014 | 0.808 +/- 0.015 | 0.881 +/- 0.014 | 0.639 +/- 0.010 |
| majority_per_language | 0.442 +/- 0.000 | 0.433 +/- 0.000 | 0.344 +/- 0.000 | 0.435 +/- 0.000 | 0.364 +/- 0.000 |
| tfidf_logreg | 0.687 +/- 0.000 | 0.694 +/- 0.000 | 0.808 +/- 0.000 | 0.835 +/- 0.000 | 0.621 +/- 0.000 |

Accuracy on unanimous versus 2-vs-1 posts (notok):

| system | unanimous | 2-vs-1 |
| --- | --- | --- |
| llm | 0.910 +/- 0.004 | 0.669 +/- 0.007 |
| encoder | 0.913 +/- 0.011 | 0.645 +/- 0.011 |

## 5. Reliance on the handle token (macro-F1, full test)

| system | tok | notok | drop (tok - notok) |
| --- | --- | --- | --- |
| llm | 0.792 | 0.790 | +0.001 |
| encoder | 0.797 | 0.788 | +0.009 |

## 6. Cost (reported side by side, no composite score)

| field | llm | encoder |
| --- | --- | --- |
| model | Qwen3-1.7B (4-bit nf4) + LoRA r16 all-linear | ai4bharat/IndicBERTv2-MLM-only (full fine-tune), lr 2e-05, batch 32, max_len 192 |
| formulation | F1 classification head | sequence classification head, cross-entropy, early stopping on val macro-F1 (patience 2, max 5 epochs) |
| hardware | Kaggle T4 (one GPU), fp16 | Kaggle Tesla T4 (one GPU), fp16 autocast |
| train_time_min | 75.52 | 5.7 |
| peak_gpu_mem_gb | 3.63 | 6.96 |
| trainable_params | 17436672 | 278042882 |
| model_size_mb | 3941.9 | 1060.7 |
| latency_ms_per_post_bs1 | 128.38 | 12.371 |

Tie-break rule (fixed in advance): lower inference latency per post at batch size 1; if within 10%, lower training time.

## 7. Notes

- Human agreement on this task is low (Krippendorff alpha 0.462 on test label_1), so small gaps are not meaningful.
- Baselines are trained on train, text with the handle token removed, with C chosen on val. They are a floor, not a competitor.
- The headline compares only the two nominated configurations. Any other runs are descriptive.
