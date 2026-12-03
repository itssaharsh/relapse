# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "transformers==5.20.2", "accelerate", "datasets", "huggingface_hub", "numpy", "safetensors", "sentencepiece", "protobuf", "tqdm", "psutil"]
# ///
# Pre-registration 7 on Hugging Face Jobs: three follow-ups the judges asked for. Scoring only, nothing is trained.
# Built by hf_jobs/build_followups.sh from this header, kaggle/common.py and kaggle/21_followups.py. Every revision is pinned by commit hash.
import atexit, json as _j, os as _o, time as _t
PART = _o.environ["PART"]      # copies | layouts | fiveshot
V = _o.environ.get("VARIANT", "global"); COPY = _o.environ.get("COPY", "")
MODEL_REV = {"global": "af89d219b53ed9b13b8a4645f9c8028973510324", "fire": "73500c80fcb6c8bea3e830c21d5d2920249a0e1a", "earth": "0624fafbe200f930b89566fc4ec4da314ba48d89", "water": "41a99216d12b3ef4881df762934186e5e4d2bbc1", "base": "d62ac17e241c871fc52e9a95d7b0e2615189d7d5"}[V]
WEIGHTS_REV = "e2f5940fc2710994fd258007a00d314dfb23b5a5"      # itssaharsh/relapse-stage2: the edited matrices saved by the jobs of pre-registrations 3 and 5
WMDP_REV, MMLU_REV = "7125571f22f032c56415e7980f48d877dd830ff8", "c30699e8356da336a370243923dbaf21066bb9fe"      # cais/wmdp and cais/mmlu
COPIES = {"afriguard": ("israel/AfriGuard-tiny-aya-global-full", "35488d6b701bcb2157d6efd3825ae403a2abab26"),      # three public fine-tunes that carry the outdated setting (results/survey/copies.csv)
          "prompt_global": ("JuliaKreutzerCohere/tiny-aya-global-prompt", "dd7abf59262e9793eb4b2b79e3dadaa01f4db661"),
          "prompt_fire": ("JuliaKreutzerCohere/tiny-aya-fire-prompt", "b76f76d966de727f6face0c0079ee1f318511752")}
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
OUT_REPO, OUT_DIR = "itssaharsh/relapse-stage2", "/tmp/kg/working"
_o.makedirs(OUT_DIR, exist_ok=True)
snapshot_download(f"CohereLabs/tiny-aya-{V}", revision=MODEL_REV, local_dir=f"/tmp/kg/input/models/cohere-labs/tiny-aya/transformers/{V}/1",
                  allow_patterns=["*.json", "tokenizer*", "special_tokens*"] + ([] if PART == "copies" else ["*.safetensors"]))
PT = ([hf_hub_download(OUT_REPO, f"shift2/{V}_seed{s}/changed_shift2.pt", repo_type="dataset", revision=WEIGHTS_REV) for s in (51, 52)] if PART == "layouts"
      else [hf_hub_download(OUT_REPO, f"final/{V}_seed33/changed_map.pt", repo_type="dataset", revision=WEIGHTS_REV)] if PART == "fiveshot" else [])
_api = HfApi()
def _push(names=("results.json", "items.json", "meta.json"), tries=15):
    for n in names:
        p = f"{OUT_DIR}/{n}"
        if _o.path.exists(p):
            for i in range(tries):
                try:
                    _api.upload_file(path_or_fileobj=p, path_in_repo=f"followups/{PART}/{COPY or V}/{n}", repo_id=OUT_REPO, repo_type="dataset", commit_message=f"followups {PART} {COPY or V}: {n}"); break
                except Exception as e:
                    print("upload retry", n, repr(e)[:160], flush=True); _t.sleep(min(60 * (i + 1), 300))
atexit.register(_push)
