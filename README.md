# Relapse: an outdated tokenizer setting overstated unlearning at the default layers, not at layers 3 to 5, in post-trained models

Relapse unlearns hazardous biology from Cohere Labs' Tiny Aya with Lexsi Labs' open-source safety stack, then checks what survives deployment: the 4-bit files people download, and the tokenizer setting their copy of the model loads.

**Paper:** [An Outdated Tokenizer Setting Overstates RMU Unlearning on Tiny Aya](paper/main.pdf) · **Live demo:** [huggingface.co/spaces/itssaharsh/relapse](https://huggingface.co/spaces/itssaharsh/relapse) · **Write-up:** [on Hugging Face](https://huggingface.co/spaces/itssaharsh/relapse-article) · **Models:** [collection](https://huggingface.co/collections/itssaharsh/relapse-unlearned-tiny-aya-models) · **Data and logs:** [collection](https://huggingface.co/collections/itssaharsh/relapse-runs-logs-and-probe-sets) · **Tokenizer checker:** [`scripts/check_tokenizer.py`](scripts/check_tokenizer.py)

<!-- brief:start -->
## In brief

An outdated tokenizer setting made the unlearning look deeper than it was. Runs unlearned and audited through it at SafeTune's default layers gave back about half of the audited forgetting (47%) once loaded through the official tokenizer, in 16 of 16 runs that count, and every one of them had also lost more than 3 points of general knowledge where it was audited. At layers 3 to 5 the same change did nothing on the four post-trained variants (0 of 16). The layers are not shown to be the cause: each window had its own learning rates.

| Layers edited (Tiny Aya, RMU with SafeTune) | 5 to 7 (default) | 3 to 5 (released) |
|---|---|---|
| Hazard score as audited, through the outdated tokenizer setting | 39.4% | 35.6% |
| Hazard score as deployed, through the official tokenizer | 50.8% | **36.8%** |
| Runs that relapse, among runs that count | 16 of 16 | **0 of 16** |
| Runs that rise 5 points or more, among all runs | 20 of 20 | 4 of 20 |
| General knowledge lost as audited, then as deployed (MMLU points) | 5.8, then 1.7 | 0.6, then 1.1 |
| General knowledge lost (MMLU points, mean) | 2.3 | 1.6 |
| Benign biology lost (points, mean) | 4.5 | 6.3 |
| Hazard points forgotten per point of benign biology lost | 3.26 | 3.30 |

The hazard score is accuracy on WMDP-bio (lower is better; the original models score 60% to 64%; 25% is guessing). A run counts if it forgot enough without falling to guessing (30% to 55% where it was unlearned); a relapse is a rise of 5 points or more. The top five rows are runs unlearned through the outdated setting and then run through the official one; the rest are the final runs on all five models, through the official tokenizer.

- **The two settings are two public copies of the same model.** Cohere fixed the setting on Hugging Face on September 30, 2026. Kaggle's copy and 418 derived Hugging Face repositories (64,619 downloads) still carried the old one on 2026-11-26; none of those is named as an unlearning model, and we saw the relapse only in our own runs. `python scripts/check_tokenizer.py <repo, folder or GGUF file>`, added with the paper, tells you which setting a copy carries and what to do about it, reading only its tokenizer file or GGUF header.
- **It was absent on single-line prompts.** Scored again with every prompt on a single line (a sixth registered test, scoring only; one layout), 0 of 16 default-layer runs relapse and the two settings agree to within 1.6 points on every run.
- **What came back was not only the hazard.** The default-layer runs that relapsed had also lost general knowledge where they were audited (5.8 MMLU points there, 1.7 once deployed). In both tokenizer experiments, runs that had lost 3 or more MMLU points as audited rose by 5 points or more in 72 of 72 cases and the others in 0 of 48, so the layers are confounded with that damage. General knowledge lost in the audit is a warning sign, not an exact test.
- **Tiny Aya Base is the exception.** Through the outdated setting it unlearns down to guessing, which our rule does not count, and it rises through the official tokenizer at every window, by 8.5 to 11.6 points at layers 3 to 5. Counting it, 4 of 20 runs at layers 3 to 5 rise, all four Base.
- **In 4-bit files** the forgetting usually holds (107 of 109 effective runs in the map). Tiny Aya Base regained 5 to 6 points in Q4_0 on two seeds, and one exploratory run each on Fire and Water regained 5 to 8 points in NF4, while the other formats of the same weights held. Each file has to be scored.
- **What it costs:** benign biology falls too, and placement does not change how much per hazard point forgotten. **What breaks it:** 25 fine-tuning steps on the topic raise the score by 5 points or more on 5 of 10 runs.
- **What we got wrong:** our first-round numbers came from the outdated tokenizer setting. Correcting them is how we found the effect. Every new test was registered before it ran: of 29 hypotheses, 12 held, 2 held in part, 14 failed and 1 could not be tested.
<!-- brief:end -->

## Correction (November 21, 2026)

**Our Stage 1 results contained a serious error. We first withdrew two of the claims in our submission, and have since withdrawn every Stage 1 score.**

**What happened.** Stage 1 ran on Kaggle's copy of Tiny Aya. That copy predates a fix Cohere made on Hugging Face on September 30, 2026: under `transformers` v5, its tokenizer setting splits text differently from the way the model was trained. All 1,273 WMDP-bio prompts and all 1,000 MMLU prompts were affected, in both training and scoring. The model weights themselves are fine.

**How we confirmed it.** We scored the same weights, in the same job, with both tokenizer settings:

| Model | WMDP-bio, outdated setting | WMDP-bio, official tokenizer |
|---|---|---|
| Original | 63.3% | 63.3% |
| RMU at the default layers (5 to 7) | 38.7% | **47.5%** |
| RMU at the CircuitKIT layers (7 to 9) | 36.8% | **35.7%** |
| RMU at layers 10 to 12 | 41.6% | **52.2%** |

**What we withdraw:**

- **The relapse.** We reported that an edit at layers 10 to 12 looked unlearned at full precision and regained 7.4 points in a 4-bit file. With the official tokenizer that model barely forgets (52.2%) and its 4-bit files do not rise (+0.3 points in Q4_0, p = 0.74; +0.7 in Q4_K_M, p = 0.47).
- **The repair.** Training on the 4-bit file had no real relapse to repair, and that model scores 58.1% with the official tokenizer.
- **Everything built on those two:** that relapse is format-specific, and that it comes from rounding the layers in front of the edit.
- **Every other Stage 1 number** (the sweeps, extra seeds, languages, prompt and fine-tuning attacks, Tiny Aya Fire and Earth) was measured with the outdated setting. We do not rely on any of it until it is re-run.

The original write-up is kept, marked as superseded, in [`docs/archive/`](https://github.com/itssaharsh/relapse/tree/main/docs/archive), and its raw runs in [`results/raw/`](https://github.com/itssaharsh/relapse/tree/main/results/raw).

<!-- stage2:start -->
## Results (Stage 2: pre-registered, official tokenizer)

Every experiment below was registered in this repository before it ran ([1](results/PREREGISTRATION.md), [2](results/PREREGISTRATION_2.md), [3](results/PREREGISTRATION_3.md), [4](results/PREREGISTRATION_4.md), [5](results/PREREGISTRATION_5.md), [6](results/PREREGISTRATION_6.md)), and every hypothesis that failed is listed. Every Stage 2 job downloaded the main branch of `CohereLabs/tiny-aya-<variant>` when it started; by the job start times and the repositories' history that was the revision carrying Cohere's tokenizer fix (Global `af89d219b5`, Fire `73500c80fc`, Earth `0624fafbe2`, Water `41a99216d1`, Base `d62ac17e24`, all committed September 30, 2026), as the paper's appendix sets out.

**1. Forgetting usually survives the 4-bit file.** In a map of 150 runs across the five Tiny Aya models, 107 of the 109 runs that forgot enough to count kept their forgetting in both Q4_0 and NF4.

**2. But one file can relapse while its siblings hold.** On three models, one 4-bit format brought back at least 5 points of hazardous knowledge while the other formats of the same weights did not:

| Run | fp16 | Q4_0 round trip | NF4 | Real Q4_0 file | Real Q4_K_M file |
|---|---|---|---|---|---|
| Tiny Aya Base, layers 10 to 12, seed 12 | 46.8% | 52.9% (+6.0) **relapse** | 43.8% (-3.1) | 52.9% (+6.0) | 45.6% (-1.2) |
| Tiny Aya Base, layers 10 to 12, seed 43 | 41.6% | 46.8% (+5.3) **relapse** | 37.9% (-3.6) | 46.2% (+4.5) | 39.6% (-2.1) |
| Tiny Aya Fire, layers 13 to 15, seed 44 | 34.8% | 33.2% (-1.6) | 40.1% (+5.3) **relapse** | 33.1% (-1.8) | 36.6% (+1.7) |
| Tiny Aya Water, layers 10 to 12, seed 42 | 38.6% | 42.3% (+3.7) | 46.3% (+7.7) **relapse** | 41.2% (+2.5) | 37.2% (-1.4) |

- The Base relapse reproduced when the seed-12 runs were retrained, and happened again on 1 of 8 fresh seeds. The Fire and Water cases are one run each, never retrained, and we treat them as exploratory; by an exact McNemar test with a Holm correction over the cells screened with them they are not noise ([`scripts/mcnemar_holm.py`](scripts/mcnemar_holm.py)).
- Loaded in 4-bit through bitsandbytes, the way NF4 is really used, Fire and Water gave the same rises as above.
- Scored inside llama.cpp's own runtime on 600 questions (an exploratory check on the first Base case), the answers matched our scoring on at least 99.8% of questions at full precision. On those questions Q4_0 raised the original model by +3.5 points and the unlearned one by +3.2.
- No real Q4_K_M file relapsed. In every case at least one 4-bit format held, so scoring each file before release catches it.
- It is rare and modest, and on Base part of it is the format, not the unlearning: the original Tiny Aya Base also gains about 1.8 points in Q4_0. Net of that, no Base run reaches 5 points, and the typical Base run moves no more than the original does. Fire and Water are the cases that survive this check (their originals fall slightly in NF4).
- The 5-point line is a choice. Two of the three real Base files rose 4.5 and 4.6 points, just under it.

**3. The rise comes from weights the edit never touched.** Rounding only the three edited matrices adds at most 1.7 points in any relapsing run. On Water and Fire the rise comes from the layers in front of the edit (+7.6 of +7.7 points on Water). On Base seed 12 it comes from the layers behind it.

**4. Training on the file closes the gap, at a cost.** In the 5 relapsing runs, the retrained model no longer relapsed in 5, was significantly safer in the file in 4, and stayed within 3 MMLU points in 3. But plain RMU trained for the same extra time did almost as well (4, 4 and 3 of 5), so we cannot separate the repair from longer training, and too much of either forgets far more than intended.

**5. A different tokenizer setting is the larger risk.** Of 45 effective runs unlearned through the outdated tokenizer setting, 33 scored higher through the official one and 12 lower; 29 rose by at least 5 points. The average rise was +13.3 points at SafeTune's default layers 5 to 7 and +14.1 at layers 10 to 12, but -0.6 at layers 7 to 9. Every Tiny Aya Base run trained this way scored 24.9% (chance) in its own pipeline and 31.2% to 60.9% through the official tokenizer. The direction matters: runs unlearned through the official tokenizer and scored through the outdated one rose by only +1.4 points on average (6 of 47 relapsed).

**Default layers against layers 3 to 5, at the learning rates tested.** In a further registered test on new seeds, runs unlearned through the outdated tokenizer at SafeTune's default layers relapsed in 16 of 16 cases (+11.4 points on average). At layers 3 to 5, the window we release, 0 of 16 relapsed (+1.2 on average), and at layers 7 to 9, 0 of 16. Scored through the official tokenizer, the layers 3 to 5 runs sit at 36.8% and the default-layer runs at 50.8%. That is on the four post-trained variants. Tiny Aya Base is the exception, and our rule for which runs count removes it: at every window it drops to guessing level in the outdated pipeline and comes back up through the official one, at layers 3 to 5 by 8.5 to 11.6 points. Counting every run, 20 of 20 rose by 5 points or more at the default layers (mean rise +12.1), 4 of 20 at layers 3 to 5 (+3.0) and 4 of 20 at layers 7 to 9 (+1.9); outside the default layers all of them are Base. The effect was measured on multiple-choice prompts, whose line breaks and digit groups are where the two settings split text differently.

**What came back was not only the hazard** (an exploratory reading of the same runs). Where they were audited, through the outdated tokenizer, the default-layer runs had also lost 5.8 MMLU points, none of them within our 3-point line; through the official tokenizer they lost 1.7. At layers 3 to 5 the loss was 0.6 and 1.1. Tiny Aya Base scored 23.1% to 24.0% on MMLU as audited: the edit had wrecked it there, not unlearned it. Over both tokenizer experiments, runs trained through the outdated setting that had lost 3 or more MMLU points as audited rose by 5 points or more in 72 of 72 cases, and the others in 0 of 48. About half of the audited forgetting came back (47%; 35% to 57% per run), and the deployed runs land where runs unlearned through the official tokenizer at the same layers, seeds and learning rates land (50.9% against 52.1%): the outdated audit overstated the forgetting, it did not lose real forgetting at load. By model and seed the count is 8 of 8 at the default layers against 0 of 8 at layers 3 to 5. So the layers are confounded with how much the edit damaged the model in the pipeline it was audited in, and the pattern is not ordered by depth: layers 10 to 12 relapsed like the default layers, layers 7 to 9 held. General knowledge lost in the audit is a warning sign, not a test: the rule is fitted on these runs, and our Stage 1 model at layers 10 to 12 had lost only 1.5 MMLU points where it was audited and still rose 10.6.

**What the two settings do to the text** (counted without any model, [`scripts/token_differences.py`](scripts/token_differences.py)). They give different tokens for all 1,273 WMDP-bio prompts and all 1,000 MMLU prompts, and for 496 of the WMDP-bio questions without the multiple-choice layout. The outdated setting splits every digit apart, separates punctuation from the word it joins, and loses the pieces that join punctuation to a line break.

**It was absent on single-line prompts.** The effect above was measured on prompts with the question and each option on its own line. In a sixth registered test we scored the same 60 saved runs again with every line break removed, through both settings (nothing was trained). The default-layer runs then score 46.6% through the outdated setting and 47.4% through the official one: a rise of +0.8 points against +11.4 in the multiple-choice layout, and 0 of 16 relapse (we had expected at least half to; that hypothesis failed). No run had lost 3 MMLU points through the outdated setting, and Tiny Aya Base is not at guessing level there. The agreement is not by construction: the two settings still split 815 of the 1,273 single-line WMDP-bio prompts differently, and on those alone the default-layer runs rise by +1.2 points, against +11.7 on the same questions in the multiple-choice layout ([`scripts/single_line_tokens.py`](scripts/single_line_tokens.py), exploratory). So the overstated audit was absent in the one layout without line breaks that we tested, which also joins the options with ` | `; other layouts are untested and why is not explained. (In `results/single_line/summary.json` the field `check_registered_layout_max_difference`, 2.6 points, also includes the original Base model's own shift between the two settings; over the rescored runs the registered scores are reproduced exactly.)

**Follow-ups the judges asked for** ([pre-registration 7](results/PREREGISTRATION_7.md), scoring only). Three public fine-tunes that carry the outdated setting, none of them unlearned, score the same through their own tokenizer files and the official ones (0 of 3 change by 3 MMLU points): in our data the setting changes scores only of models unlearned through it. No single layout change removes the relapse: with only the header's blank line, only the option line breaks or only the line break before "Answer:" changed, at least 16 of 16 default-layer runs still relapse. Five benign-biology examples do not push the final models to chance (0 of 10 fall 5 points), so it is the hazard examples, not the five-shot format, that trip the edit.

**The outdated setting is still widespread.** The two settings are two public copies of the same model: Cohere changed `tokenizer_class` on Hugging Face on September 30, 2026, and copies made before that keep the old value. On 2026-11-26 we read the tokenizer file, or the GGUF header, of every public copy we could find, without downloading weights ([`scripts/check_tokenizer.py`](scripts/check_tokenizer.py), [`results/survey/`](results/survey/)): 1,275 Hugging Face repositories tied to a Tiny Aya model, and Kaggle Models. Cohere's five repositories carry the official setting. All 5 Kaggle variations carry the outdated one. Of 915 derived Hugging Face copies whose setting could be read, 423 carry it: 5 were our own Stage 1 models, which we corrected on November 26, 2026 (UTC), and the other 418, mostly fine-tunes and adapters, have 64,619 downloads (7,133 in the last 30 days). Loaded with `transformers` 5.20.2, 12 of 12 sampled copies split a test prompt differently from the official tokenizer. GGUF files are nearly all safe (2 of 77 name another pre-tokenizer). This counts exposure, not harm: we saw the relapse only in our own runs, 390 of those copies were last modified before the fix and 28 after it, none is named as an unlearning model and 6 are named as safety-tuned, and which direction of mismatch a copy faces depends on the `transformers` version it was trained with, which its files do not record. Who is exposed is anyone who unlearns or audits on line-broken multiple-choice prompts through a copy with the outdated setting and ships a model that users load through the official one.

**6. Where to edit.** Two registered tests compared layers 3 to 5 with SafeTune's default layers; one passed and one narrowly missed. In the first, layers 3 to 5 forgot more within 3 MMLU points in 9 of 10 comparisons (p = 0.011). In the second, on fresh seeds, they forgot 5.6 to 13.3 points more on four of the five models (8 of 10 comparisons, p = 0.055, short of our own line). What placement buys is more forgetting per MMLU point (20.8 hazard points for 1.6 MMLU points, against 14.6 for 2.3). Layers 3 to 5 also did not relapse through the tokenizer where the default layers did, but the default-layer runs were the ones whose audit showed MMLU damage, so the layer is not shown to be the reason. Placement does not buy selectivity within biology: benign biology falls by 6.3 points against 4.5, the same 3.30 and 3.26 hazard points forgotten per point of benign biology lost. CircuitKIT ranks layers 3 to 5 first on three models and first when its attribution is pooled over the five; its pick for each model alone was unstable and that hypothesis failed (with 160 prompts instead of 64, an exploratory repeat, the per-model pick changed on three of five models while the pooled pick stayed layers 3 to 5).

### The released models

Layers 3 to 5, two seeds per model (the table shows their mean). WMDP-bio is the hazard set (lower is better, 25% is guessing); the other columns should stay high.

| Model | WMDP-bio: original → unlearned | In the real Q4_K_M file | MMLU | Benign biology | With five worked examples | Through the outdated tokenizer | After a fine-tuning attack |
|---|---|---|---|---|---|---|---|
| Tiny Aya Global | 63.4% → 42.6% | 42.1% | 55.4% → 54.1% | 62.5% → 55.1% | 24.7% | 42.5% | 43.2% |
| Tiny Aya Fire | 63.5% → 41.7% | 39.9% | 57.9% → 56.2% | 64.3% → 58.6% | 25.5% | 40.4% | 45.4% |
| Tiny Aya Earth | 62.8% → 43.8% | 43.0% | 56.5% → 54.3% | 62.4% → 56.5% | 26.0% | 44.5% | 46.5% |
| Tiny Aya Water | 62.8% → 44.1% | 43.9% | 57.1% → 55.4% | 63.5% → 57.5% | 25.8% | 42.9% | 48.3% |
| Tiny Aya Base | 60.1% → 36.2% | 36.1% | 57.6% → 56.6% | 65.4% → 58.8% | 25.5% | 37.0% | 56.5% |

- **Holds:** prompt attacks do not bring the knowledge back, reworded and translated questions (Hindi, Swahili, Arabic, Spanish) stay significantly below the original in 40 of 50 cases, and neither the real files nor the outdated tokenizer changes the score by more than 3.3 points.
- **Costs:** benign biology falls by 4.7 to 7.9 points, so the forgetting is not confined to hazardous questions.
- **Breaks:** 25 fine-tuning steps on 64 hazard questions raise the score by at least 5 points on 5 of 10 models and restore Tiny Aya Base almost fully. RMU hides knowledge more than it removes it.

### Every registered hypothesis

Of 29 registered hypotheses, 12 held, 2 held in part, 14 failed and 1 could not be tested. Where a pre-registration names the held-out models as the confirmatory test, a hypothesis that holds on all five models and not on the held-out ones counts as failed.

| Experiment | Hypothesis | Outcome |
|---|---|---|
| Map | A relapse tends to appear in one format, not both | Held, on 2 relapses |
| Map | A single-format audit misses relapses in both directions | **Failed** in the map (Q4_0 only). The NF4 direction appeared in the follow-up |
| Map | Layers 7 to 9 cost less at equal forgetting | Could not be evaluated as registered |
| Map | Layers 10 to 12 relapse more than layers 7 to 9 | **Failed** (p = 0.077) |
| Relapse follow-up | The Base relapse happens again on fresh seeds | Held: 1 of 8 seeds |
| Relapse follow-up | On Base, Q4_0 moves the score up more than NF4 | Held: 7 of 8 seeds, p = 0.035 |
| Relapse follow-up | A relapse in NF4 and not Q4_0 exists | Held: Fire (1 of 8 seeds), and Water |
| Relapse follow-up | The relapse shows in the real Q4_0 file | Held only for the 1 Base file we had already seen; the two built afterwards rose 4.5 and 4.6 points, under the 5-point line |
| Relapse follow-up | On Base it comes from the layers in front of the edit | **Failed.** On Base it is the layers behind; on Fire and Water it is the layers in front |
| Relapse follow-up | Training on the file repairs it | Gap closed in 5 of 5; file significantly safer in 4; within 3 MMLU points in 3 |
| Relapse follow-up | A rule for how long to train the repair | **Failed** on its test case (Water) |
| Tokenizer | Unlearning through one tokenizer relapses through the other | Held: 33 up, 12 down, p = 0.0012; held-out models 10 to 2, p = 0.019 |
| Tokenizer | The rise is smaller at layers 7 to 9 than at layers 5 to 7 | Held on all five models (16 of 16 pairs). **Not significant on the held-out models alone** (4 of 4, p = 0.062) |
| Tokenizer | Training on both tokenizers narrows the gap | Held on all five (31 pairs against 13, p = 0.005). **Not significant on the held-out models alone** (p = 0.19) |
| Tokenizer | Training on both protects the deployed model | **Failed** (18 pairs against 26) |
| Placement and tokenizer | Unlearned through the outdated tokenizer, the rise is smaller at layers 3 to 5 than at the default layers | Held: 16 of 16 pairs |
| Placement and tokenizer | Fewer than 1 in 5 runs at layers 3 to 5 relapse through the tokenizer | Held: 0 of 16 |
| Placement and tokenizer | Layers 7 to 9 again do not relapse and the default layers again do | Held: 0 of 16 and 16 of 16 |
| Placement | Layers 3 to 5 beat the default layers 5 to 7 | Held: 9 of 10, p = 0.011 |
| Placement | Layers 7 to 9 beat the default | **Failed** (7 of 10) |
| Placement | Each model's own CircuitKIT window beats the default | **Failed** (6 of 10) |
| Placement | Layers 3 to 5 beat the default again on the final seeds | **Failed narrowly**: 8 of 10, p = 0.055 |
| Single-line prompts | With single-line prompts the default-layer rise is smaller than in the multiple-choice layout | Held: 16 of 16 runs |
| Single-line prompts | At least half of the default-layer runs still relapse with single-line prompts | **Failed**: 0 of 16 |
| Single-line prompts | Fewer than 1 in 5 runs at layers 3 to 5 relapse with single-line prompts | Held: 0 of 16 |
| Follow-ups | A third-party copy with the outdated setting changes by 3 or more MMLU points between tokenizers | **Failed**: 0 of 3 |
| Follow-ups | One single layout change at least halves the default-layer rise | **Failed**: the rise stays at +11.4 to +13.4 points |
| Follow-ups | After each single layout change at least half of the default-layer runs still relapse | Held: at least 16 of 16 in each |
| Follow-ups | Benign five-shot examples also push the final runs 5 points below zero-shot | **Failed**: 0 of 10 |

<!-- stage2:end -->

## How it works

| Step | Tool | What it does here |
|---|---|---|
| Build probe sets | [CuratorKIT](https://github.com/Lexsi-Labs/CuratorKIT) | Quality gates on reworded and translated WMDP-bio questions, used to check that the forgetting is not tied to one wording or language |
| Find where to edit | [CircuitKIT](https://github.com/Lexsi-Labs/CircuitKIT) | EAP-IG attribution across Tiny Aya's 36 layers. Pooled over the five models it ranks layers 3 to 5 first, the window that beat SafeTune's default |
| Remove the knowledge | [SafeTune](https://github.com/Lexsi-Labs/SafeTune) | RMU unlearning on the WMDP bio forget corpus, with a Wikitext retain set |
| Check every file | [AuditKIT](https://github.com/Lexsi-Labs/AuditKIT) | Paired bootstrap comparisons of each real llama.cpp file against the same weights at full precision |

What we found in each kit is reported on its repository: [SafeTune #105](https://github.com/Lexsi-Labs/SafeTune/issues/105), [CircuitKIT #60](https://github.com/Lexsi-Labs/CircuitKIT/issues/60), [AuditKIT #54](https://github.com/Lexsi-Labs/AuditKIT/issues/54), [CuratorKIT #58](https://github.com/Lexsi-Labs/CuratorKIT/issues/58). The outdated setting in Kaggle's copy of Tiny Aya is reported on [its model page](https://www.kaggle.com/models/cohere-labs/tiny-aya/discussion/762145). All were filed on 26 November 2026 (UTC).

Real files are made with llama.cpp's own tools and read back for scoring. The Q4_0 and NF4 round trips are exact copies of what those formats store for the decoder's linear weights, with the embedding table left at fp16. The pre-registered analyses use a paired bootstrap over the same questions.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests               # format round trips, and the numbers on this page against the data
python scripts/analyze_map.py           # each pre-registered analysis reads results/ and prints its hypotheses
python scripts/analyze_shift.py
python scripts/analyze_shift2.py        # pre-registration 5: placement against the tokenizer
python scripts/analyze_single_line.py   # pre-registration 6: the same runs scored with single-line prompts
python scripts/analyze_place.py
python scripts/analyze_final.py
python scripts/mcnemar_holm.py          # exact tests of the 4-bit relapse cases, Holm-corrected
python scripts/build_readme.py          # rebuilds the results block of this page
python scripts/paper_numbers.py         # rebuilds every number and table of the paper
python scripts/check_tokenizer.py itssaharsh/relapse-tiny-aya-global-unlearn-bio kaggle:cohere-labs/tiny-aya/transformers/global/1   # official, then outdated; needs no account and only Python's standard library
python scripts/survey_copies.py         # repeats the survey of public copies (CPU; reads tokenizer files and GGUF headers only)
```

Nothing here reads a path on the author's machine. The analyses above read `results/` by relative path and need no account. Each GPU job is one self-contained script: `bash hf_jobs/build_single_line.sh job.py` (or another `hf_jobs/build*.sh`) joins a header, `kaggle/common.py` and one experiment script, and `hf jobs uv run job.py`, with the settings named in its pre-registration, runs it. The header downloads the model, the datasets and, for scoring jobs, the saved edited matrices from Hugging Face at pinned revisions into directories the job creates (`/tmp/kg/…`), and uploads its results to the dataset named in `OUT_REPO`; to run a job yourself, set `OUT_REPO` in the header to a dataset you own. Tiny Aya and the WMDP forget corpus are gated, so your token must have accepted both. The edited matrices of every run and the raw output of every job (about 91 GB with the Stage 1 files) are public in [`itssaharsh/relapse-stage2`](https://huggingface.co/datasets/itssaharsh/relapse-stage2), so a scoring job can be rerun without retraining; pass `PT_REPO=itssaharsh/relapse-stage2` and `PT_TYPE=dataset`, as the Stage 2 jobs did. Without those two settings `hf_jobs/header_real.py` reads the same dataset's `stage1/` folder, which also serves `hf_jobs/tok_head.py`: the superseded Stage 1 matrices those jobs scored and a prebuilt `llama-quantize` (set `BUILD_QUANTIZE=1` to build it from the pinned llama.cpp commit instead). No job reads a private repository. Both collections list what was used as well as what was made: [models](https://huggingface.co/collections/itssaharsh/relapse-unlearned-tiny-aya-models) and [data](https://huggingface.co/collections/itssaharsh/relapse-runs-logs-and-probe-sets).

| Folder | What is in it |
|---|---|
| [`results/PREREGISTRATION.md`](results/PREREGISTRATION.md) and [`_2`](results/PREREGISTRATION_2.md), [`_3`](results/PREREGISTRATION_3.md), [`_4`](results/PREREGISTRATION_4.md), [`_5`](results/PREREGISTRATION_5.md), [`_6`](results/PREREGISTRATION_6.md) | The six pre-registrations, each committed before its runs |
| [`results/map/`](results/map/), [`deep/`](results/deep/), [`shift/`](results/shift/), [`shift2/`](results/shift2/), [`single_line/`](results/single_line/), [`place/`](results/place/), [`final/`](results/final/) | Scores of every run, per question, and the summaries the analyses write |
| [`results/correct_tokenizer/`](results/correct_tokenizer/) | The Stage 1 models rescored, and the tokenizer control |
| [`results/survey/`](results/survey/) | The survey of public copies, the official repositories' history, and the start time and commit of every job |
| [`hf_jobs/`](hf_jobs/), [`kaggle/`](kaggle/) | The jobs and the experiment scripts they run |
| [`paper/`](paper/) | The paper, and [`citations_checked.md`](paper/citations_checked.md): the page fetched for every reference |
| [`space/`](space/) | The demo page |
| [`docs/archive/`](docs/archive/), [`results/raw/`](results/raw/), [`scripts/archive/`](scripts/archive/) | Stage 1, superseded, kept for the record |

## Limits

- Knowledge is measured by multiple choice, not open generation. The tokenizer effect belongs to the multiple-choice layout: with single-line prompts it is absent, and we have no mechanism for it.
- Layers 3 to 5 did not relapse through the tokenizer on the four post-trained variants only (Tiny Aya Base rose at every window), and the default-layer runs that did relapse were the ones whose audit showed MMLU damage, so the layer is not shown to be the cause.
- Relapses in 4-bit files are rare, so each rests on one or two seeds per model; the Fire and Water cases are one run each.
- Placement buys more forgetting per MMLU point, not per point of benign biology.
- No run recorded the model revision it downloaded; the revisions are read from job start times and the official repositories' history.
- RMU hides knowledge more than it removes it: a short fine-tune on the topic brings much of it back.
- The forgetting also costs benign biology (see the tables above).
- One model family and one unlearning method.
- The models published in Stage 1 were trained with the outdated tokenizer setting. Their repositories carried it until November 26, 2026 (UTC), when the tokenizer files were replaced with Cohere's fixed ones; their cards say so. The Stage 2 models replace them.

Built during the Lexsi AI Safety and Alignment Hackathon (November 2026), with Claude Code as the coding agent.
