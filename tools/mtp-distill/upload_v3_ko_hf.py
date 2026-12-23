#!/usr/bin/env python3
"""Upload V3-KO distilled MTP GGUF, eval report, and updated README.md to HuggingFace."""
from __future__ import annotations

import os
import time
from huggingface_hub import CommitOperationAdd, HfApi


def main() -> None:
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    repo_id = "junikimm717/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-MTP-GGUF"
    api = HfApi()

    ops = [
        CommitOperationAdd(
            path_in_repo="mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0-v3-ko.gguf",
            path_or_fileobj="models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0-v3-ko.gguf",
        ),
        CommitOperationAdd(
            path_in_repo="eval_report_v3_ko.json",
            path_or_fileobj="bench/mtp-distill-v3-ko/eval_report.json",
        ),
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj="bench/mtp-distill-v3-ko/HF_MODEL_CARD.md",
        ),
    ]

    t0 = time.time()
    print(f"[hf] uploading V3-KO GGUF + eval_report_v3_ko.json + README.md to {repo_id} ...", flush=True)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Add V3-KO Korean + multilingual distilled MTP head (Q8_0) and dual KO+EN eval report",
    )
    print(f"[hf] DONE in {time.time() - t0:.1f}s: {info.commit_url}", flush=True)
    print("[hf] repo files:", api.list_repo_files(repo_id))


if __name__ == "__main__":
    main()
