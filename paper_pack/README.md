# Paper source pack

Read this file first when structuring the paper. The test comparison has already been run. Use the numbers in this folder. Do not rerun `compare/compare.py`, refit a threshold, or pick a different winner.

Generated 2026-12-16 08:15 UTC by:

```
python compare/compare.py
```

That is the default run: 10,000 paired bootstrap resamples, NumPy seed 0. The tree at run time was `8cf667a` on `main`. The script wrote `compare/comparison_report.md` and `compare/comparison_summary.csv`. The copies in this folder are those files. `llm_cost.json` and `encoder_cost.json` are copies of the submitted cost files.

## Decision

There is no significant difference on the headline comparison. The pre-registered tie-break sends the encoder forward, because its inference latency is lower.

Headline definition, fixed before these results were seen:

- Target is `label_1` (gendered abuse directed at a person of marginalized gender). Positive class is 1.
- Score each post at probability threshold **0.5**.
- `p_pos` in both `final_predictions.csv` files is the model's own positive-class probability. Nothing was shifted, rescaled, calibrated, or threshold-tuned after training.
- Headline metric is **macro-F1** (mean of the two class F1s), on the **full test set**, **notok** text, **mean of seeds 42, 43 and 44**.
- A winner requires the paired bootstrap 95% CI of (LLM macro-F1 − encoder macro-F1) to exclude 0 on **both** the full test set and the unanimous subset, with the same sign. Otherwise the tie-break applies.
- Tie-break: lower `latency_ms_per_post_bs1`. If the two latencies are within 10% of each other, lower `train_time_min`.
- `notok` removes the literal string `<handle replaced>`, collapses whitespace, and strips. `tok` is the text as stored. The headline is notok. Tok is reported beside it.
- Std in the report is NumPy's standard deviation over the three seeds (divide by 3, not by 2).
- The baselines have one fitted model, so their reported std is 0. They were not trained three times.

Headline numbers (notok, mean ± std over 3 seeds):

| Eval set | n | LLM macro-F1 | Encoder macro-F1 | LLM − encoder | 95% CI | CI excludes 0 |
| --- | ---: | --- | --- | --- | --- | --- |
| full test | 3756 | 0.790 ± 0.003 | 0.788 ± 0.010 | +0.002 | [−0.009, +0.013] | no |
| unanimous | 2436 | 0.873 ± 0.005 | 0.881 ± 0.014 | −0.008 | [−0.022, +0.005] | no |

Both headline intervals include 0, and the point estimates have opposite signs (LLM slightly higher on the full set, encoder slightly higher on the unanimous subset). Either fact is enough to refuse a winner.

Latency at batch size 1, the tie-break number: encoder 12.371 ms/post, LLM 128.38 ms/post. The gap is far larger than 10%, so training time is not consulted. Training time is 5.7 min (encoder, notok seed 42) versus 75.52 min (LLM, notok seed 42).

Tok is not the headline. On tok, the full-test CI also includes 0 (−0.005, CI [−0.016, +0.006]). On the tok unanimous subset the CI excludes 0 in the encoder's favour (−0.019, CI [−0.032, −0.007]). That subset does not decide the comparison.

## Scoring and data rules to state in the paper

- Test posts: 3,756 usable rows. Unanimous subset: `agree_1 == 1`, 2,436 posts. The rest are 2-vs-1.
- Krippendorff's alpha on test `label_1` is about 0.462 (DATA_CARD: 0.461621 on 3,707 three-annotator posts). Small gaps are not meaningful.
- Languages: English, Hindi, Tamil. Per-language macro-F1 is in section 4 of `comparison_report.md`.
- Empty `label_1` rows are dropped before scoring. Train has 17,290 usable rows and val has 1,931.
- Val labels are mostly single-annotator. Test is a three-annotator majority. Val scores are expected to sit above test scores. Do not treat a val number as a test number.
- The ICON 2023 figure of 0.616 is on test with an unverified F1 definition. It is not comparable to these macro-F1 numbers.
- Baselines are a floor, trained on train with notok text. C for logistic regression was chosen on val from {0.3, 1.0, 3.0}, so that val baseline is slightly optimistic. Features are word TF-IDF (1–2 grams, min_df 2, sublinear_tf, max 200,000) plus char_wb TF-IDF (2–5 grams, min_df 3, sublinear_tf, max 300,000), then `LogisticRegression` with `class_weight="balanced"`. Majority baseline is the majority class inside each language on train.
- Test macro-F1 of the floors (notok): majority per language 0.412, TF-IDF + logistic regression 0.757. Both nominated systems are above the TF-IDF floor (LLM 0.790, encoder 0.788).
- A threshold tuned on val may be mentioned only as a separate, clearly labelled analysis. It is never the winner. No such threshold was used here.

Full metric rows (macro-F1, positive-class F1, precision, recall, accuracy, AUROC, PR-AUC; by system, variant, and subset) are in `comparison_summary.csv`. Columns: `system, variant, subset, n, metric, mean, std`. Systems: `llm`, `encoder`, `majority_per_language`, `tfidf_logreg`. Subsets include `full`, `unanimous`, `two_vs_one`, `lang_en`, `lang_hi`, `lang_ta`.

## Nomination commits

Section 2 of `comparison_report.md` prints 2026-11-06 for both teams. That timestamp is commit `563decd` (`lead: align CLAUDE.md with briefs`), which contains the word NOMINATE inside both teams' `CLAUDE.md` files. The script's status "OK" is still right, because the prediction files were committed later. The dates to cite are the team nomination commits:

- LLM: `78655e0`, 2026-11-14, `llm: NOMINATE A3 Qwen3-1.7B F1 head, QLoRA r16 all-linear, 2 epochs`. Predictions file first committed 2026-11-16.
- Encoder: `d541cd7`, 2026-11-21, `encoder: NOMINATE indicbert lr2e-05 bs32 ml192`. Predictions file first committed 2026-12-08.

Each nomination was chosen on validation, notok, before that team's test predictions were committed.

## Systems that enter the headline

Only these two configurations are the comparison. Every other run in `llm/STATE.md` and `encoder/STATE.md` is descriptive and was not scored on test by `compare.py`.

### LLM: A3

Source of truth: `llm/STATE.md` nomination section and `llm_cost.json`.

- Model: `Qwen/Qwen3-1.7B`, revision `70d244cc86`. Apache-2.0.
- Formulation F1: sequence-classification head. `p_pos` is the raw softmax probability of the positive class.
- QLoRA, 4-bit nf4, float16 compute, one Kaggle T4.
- LoRA r=16, alpha=32, dropout=0.05, all linear layers. 17,436,672 trainable parameters.
- Learning rate 2e-4, 2 epochs, batch 8 with gradient accumulation 2, warmup 0.05, max length 317 for both tok and notok.
- No class weights.
- Cost (notok seed 42 unless noted): train 75.52 min (mean over the 6 final runs 74.2 min), peak GPU memory 3.63 GB, checkpoint size 3941.9 MiB (base bf16 weights plus adapter), latency 128.38 ms/post. Latency repeats were 129.32, 127.8, 128.38 ms; the reported value is the median of those three means. Protocol: first 500 rows of `val.csv`, notok, batch size 1, 20 untimed warm-up posts, CUDA synchronize, everything from raw text to `p_pos`.
- Why this config was nominated, from val only: notok macro-F1 0.770, tied with the F2 Yes/No model (0.768) and Qwen3-4B (0.768) within bootstrap noise, and the cheapest of the three. On val it was the only one of those whose lead over TF-IDF (0.747) had a 95% CI above zero (+0.002 to +0.043). That is a validation claim, not the test result.
- Not in the headline: F2 generative Yes/No, Qwen3-4B, zero-shot and few-shot prompting, and the earlier LoRA ablations (attention-only, r=32, 3 epochs).

### Encoder: IndicBERT v2

Source of truth: `encoder/STATE.md` and `encoder_cost.json`.

- Model: `ai4bharat/IndicBERTv2-MLM-only`, full fine-tune, 278,042,882 trainable parameters. BERT-style, MIT license. Chosen over IndicBERT v1, which is an older ALBERT.
- `AutoModelForSequenceClassification`, 2 labels, cross-entropy, `p_pos` from softmax. Class weights off.
- Learning rate 2e-5, batch 32, max length 192 (0% of train truncated), up to 5 epochs, early stopping patience 2 on val macro-F1.
- AdamW with no decay on bias and LayerNorm, linear schedule, warmup 10%, weight decay 0.01, gradient clip 1.0, float16 autocast, one Kaggle Tesla T4.
- Cost: train 5.7 min on notok seed 42 (mean over the 6 final runs 8.4 min), peak GPU memory 6.96 GB (max over the 6 runs), model size 1060.7 MiB, latency 12.371 ms/post. Latency repeats were 12.477, 12.301, 12.371 ms.
- The T4 run used Kaggle's preinstalled torch 2.11.0+cu130. The seed-42 grid used torch 2.11.0+cu128. Same version number, different CUDA build. Say so.
- Why this config was nominated, from the seed-42 val grid (48 runs): highest notok val macro-F1, 0.781 (en 0.738, hi 0.741, ta 0.790), also the highest median across its six configs, and it never collapsed. XLM-R's best notok val score was 0.777, 0.003 behind, inside seed noise. The pre-declared rule picks the highest notok val macro-F1. Write that the rule picked IndicBERT. Do not write that it clearly beat XLM-R.
- Not in the headline: MuRIL, mBERT, and XLM-R. MuRIL and mBERT map about a quarter of posts to `[UNK]`; IndicBERT and XLM-R about 2%. Text was not modified to fix that.

## Handle token

Full-test macro-F1, mean over seeds, from the report (the drop column is tok minus notok, rounded):

| System | tok | notok | tok − notok |
| --- | ---: | ---: | ---: |
| LLM | 0.792 | 0.790 | +0.001 |
| Encoder | 0.797 | 0.788 | +0.009 |

## Files

| File | What it is |
| --- | --- |
| `comparison_report.md` | Official report, including the decision table, supporting metrics, language split, cost, and the nomination-date caveat above |
| `comparison_summary.csv` | Every metric the report was built from |
| `llm_cost.json` | Submitted LLM cost and model string |
| `encoder_cost.json` | Submitted encoder cost and model string |

Longer sources, already in the repo:

- `TEAM_AGREEMENTS.md` sections 2 and 3: hardware, latency protocol, and the 0.5 / raw-`p_pos` rule
- `llm/ARCHITECTURE.md`, `llm/STATE.md`
- `encoder/ARCHITECTURE.md`, `encoder/STATE.md`
- `data_v1/DATA_CARD.md`: label wording, aggregation, split construction, alpha, license (Uli, CC BY 4.0)

`llm/STATE.md` still says the FINAL commit was pending and that protocol latency was not yet measured. Both are stale. The FINAL commit is on `main`, and the latency in `llm_cost.json` is the protocol number.
