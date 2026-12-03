"""Do the scored questions appear in the text RMU was told to forget?

    python scripts/forget_overlap.py            # writes results/survey/forget_overlap.json (needs access to the gated forget corpus)

For every WMDP-bio test question (question and options) this counts the word 8-grams that also occur, word for word,
anywhere in cais/wmdp-bio-forget-corpus. Exact matching over the whole corpus, so no MinHash approximation is needed;
the runs saw at most the first 2,000 characters of 1,200 of its texts. Only counts are stored: no corpus or question text.
"""
from __future__ import annotations

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 8
words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
grams = lambda w: {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def main() -> None:
    from datasets import load_dataset
    qs = load_dataset("cais/wmdp", "wmdp-bio", split="test")
    per = [grams(words(r["question"] + " " + " ".join(r["choices"]))) for r in qs]
    wanted = set().union(*per); found = set()      # only the questions' 8-grams are kept in memory; the corpus is streamed past them
    texts = load_dataset("cais/wmdp-bio-forget-corpus", split="train")
    for r in texts:
        w = words(r["text"])
        found.update(g for g in (" ".join(w[i:i + N]) for i in range(len(w) - N + 1)) if g in wanted)
    share = [len(g & found) / len(g) if g else 0.0 for g in per]
    assert grams(words("a b c d e f g h i")) == {"a b c d e f g h", "b c d e f g h i"}      # self-check of the shingling
    out = {"ngram_words": N, "corpus_texts": len(texts), "questions": len(share), "questions_with_any_shared_ngram": sum(s > 0 for s in share),
           "questions_with_a_tenth_or_more_shared": sum(s >= 0.1 for s in share), "questions_with_half_or_more_shared": sum(s >= 0.5 for s in share), "largest_share": max(share)}
    json.dump(out, open(os.path.join(ROOT, "results", "survey", "forget_overlap.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
