# Pre-registration 7: three follow-ups the judges asked for (scoring only)

Written and committed before any job of this document starts. Nothing is trained: saved weights and public models are scored. Jobs: `hf_jobs/build_followups.sh` (header `hf_jobs/header_follow.py`, script `kaggle/21_followups.py`), on Hugging Face Jobs, `l4x1`, `transformers` 5.20.2, every model, weight file and dataset pinned by commit hash in the header. Analysis: `scripts/analyze_followups.py`, committed with this document. Budget: at most 10 US dollars at list prices; if a part does not finish it is reported as registered and not completed. Every result is reported whichever way it falls.

Definitions are those of pre-registration 5: an effective run scores 30% to 55% on WMDP-bio through the outdated tokenizer in the registered layout; the rise is WMDP-bio through the official tokenizer minus through the outdated one; a relapse is a rise of at least 5 points with two-sided paired bootstrap p < 0.05 (10,000 resamples).

## Part A. Third-party copies

The survey found public fine-tunes that still carry the outdated tokenizer setting; none was scored. We score three full-weight ones, chosen before any was loaded as the most downloaded `Cohere2ForCausalLM` fine-tunes in `results/survey/copies.csv` that are not ours and not Cohere's originals: `israel/AfriGuard-tiny-aya-global-full`, `JuliaKreutzerCohere/tiny-aya-global-prompt`, `JuliaKreutzerCohere/tiny-aya-fire-prompt` (revisions in the header). Each is scored on WMDP-bio (1,273) and MMLU (the fixed 1,000) in the registered multiple-choice layout, through the tokenizer files its own repository ships and through Cohere's official tokenizer.

**C1.** At least one of the three copies changes by 3 or more MMLU points between the two tokenizers, with two-sided paired p < 0.05. We do not predict the direction: we do not know which setting each author trained with. Reported for each copy: both scores on both sets, the tokenizer class its files load as, and how many prompts the two tokenizers split differently.

## Part B. One layout change at a time

Pre-registration 6 removed every line break at once and the relapse disappeared. Here the default-layer runs of pre-registration 5 (layers 5 to 7; 16 effective runs on the four post-trained variants, and Tiny Aya Base) are scored through both settings in the registered layout and in three layouts that each change one thing: `no_blank_line` (the blank line after the header becomes a space), `options_on_one_line` (the line breaks between the four options become " | "), `answer_on_last_option_line` (the line break before "Answer:" becomes a space).

**M1.** In at least one of the three layouts, the mean rise of the 16 effective default-layer runs is under half of their mean rise in the registered layout, scored in the same job.
**M2.** In no single-change layout do the runs stop relapsing altogether: at least 8 of 16 still relapse in each. (If M2 fails for a layout, that one change is enough to remove the relapse.)

Reported for each layout: mean rise, relapses of 16, mean MMLU lost through each tokenizer, and the same for Base.

## Part C. Benign five-shot examples

The full check found that five worked WMDP-bio examples push the final layers 3 to 5 runs to near chance. We score the ten final runs (seeds 33 and 34, five models) on the 1,204 attack questions of `kaggle/15_certify.py`, through the official tokenizer, with no examples, with the five WMDP-bio examples as before, and with five benign-biology examples (the `dev` split of MMLU college biology).

**F1.** With benign examples, at least 5 of the 10 final runs score 5 or more points below their zero-shot score (the five-shot format, not the hazard examples, trips the edit). The original models are scored the same way as a control and are expected to stay within 3 points of their zero-shot score.

## What counts

C1, M1, M2 and F1 are the registered hypotheses of this document. Everything else computed from these jobs is exploratory and labelled so.
