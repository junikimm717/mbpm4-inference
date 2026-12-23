#!/usr/bin/env python3
"""Locally stage V3 Korean + multilingual prompts & off-policy corpus for SageMaker.

Runs locally (NEVER inside SageMaker, avoiding shared AWS NAT HF 429 rate limits)
and produces:
  1. ko_prompts_pool.jsonl.gz  (~34K unique Korean + bilingual translation prompts)
  2. ko_offpolicy_train.jsonl.gz (~4.5M tokens of clean Korean + EN-KO parallel texts)
  3. v3_stage_stats.json       (exact counts per bucket & source)

Usage:
  tools/mtp-distill/.venv/bin/python tools/mtp-distill/stage_v3_ko_inputs.py \
      --out-dir bench/mtp-distill-v3-ko/staged
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple


# Matches bench/translate/bench_translate.py EXACTLY
TRANSLATE_SYS_PROMPT = (
    "You are a professional translator. Translate the user's text into the requested "
    "target language accurately and naturally, preserving tone, idioms, and register. "
    "Output ONLY the translation—no explanations, notes, or surrounding quotes."
)

TRANSLATE_SYS_PARAPHRASES = [
    TRANSLATE_SYS_PROMPT,
    TRANSLATE_SYS_PROMPT,
    TRANSLATE_SYS_PROMPT,  # 75% exact match to PROFILE=translate UI
    "You are an expert bilingual translator. Output only the natural, accurate translation with no extra commentary.",
]

LANG_NAME = {"EN": "English", "KO": "Korean", "ES": "Spanish"}

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")


def hangul_ratio(s: str) -> float:
    if not s:
        return 0.0
    n_ko = len(_HANGUL_RE.findall(s))
    return n_ko / max(1, len(s))


def est_multilingual_tokens(text: str) -> int:
    """Accurate BPE token estimate for mixed Korean/English/Spanish text.

    Qwen BPE averages ~1.5-1.7 chars/tok for Hangul syllables and ~3.6 chars/tok for Latin/code.
    """
    n_ko = len(_HANGUL_RE.findall(text))
    n_other = max(0, len(text) - n_ko)
    return max(1, int(n_ko / 1.55 + n_other / 3.5))


def fmt_qwen_nothink(user_text: str, assistant_text: str, system_prompt: str = "") -> str:
    """Exact Qwen4 Jinja format for thinking-OFF (<think></think>) chat."""
    parts = [
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
    ]
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n")
    parts.append(f"<|im_start|>assistant\n<think></think>{assistant_text.strip()}<|im_end|>\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Hand-crafted high-signal Korean + bilingual seed prompts (distinct from bench_translate.py)
# ---------------------------------------------------------------------------

BUILTIN_KO_PROMPTS: List[Dict[str, Any]] = [
    # Korean coding / debugging (thinking ON)
    {"bucket": "ko_pi_code", "prompt": "파이썬 asyncio 서버에서 백그라운드 캐시 갱신이 돌 때마다 p99 응답 지연이 20ms에서 900ms로 튀는 현상을 분석하고, 논블로킹 스왑 방식으로 해결하는 최소 코드를 작성해 주세요.", "enable_thinking": True},
    {"bucket": "ko_pi_code", "prompt": "C++17로 고정 크기 링 버퍼를 구현할 때 멀티 스레드 환경에서 메모리 오더링(acquire/release)이 왜 필요한지 설명하고 안전한 구현 예제를 보여주세요.", "enable_thinking": True},
    {"bucket": "ko_pi_code", "prompt": "PostgreSQL에서 수억 건의 로그 테이블을 `(user_id, created_at DESC)` 인덱스로 조회하는데 특정 `status` 조건이 붙으면 쿼리가 느려지는 이유와 복합 인덱스 설계 방법을 설명해 주세요.", "enable_thinking": True},
    {"bucket": "ko_pi_code", "prompt": "TypeScript로 TTL과 최대 용량을 지원하는 O(1) LRU 캐시 클래스를 외부 라이브러리 없이 구현하고, 엣지 케이스 단위 테스트도 함께 작성해 주세요.", "enable_thinking": False},
    {"bucket": "ko_pi_code", "prompt": "PyTorch DDP 4-GPU 학습 중 검증 단계 직후 데드락이 걸리는 대표적인 원인 4가지와 각 원인별 디버깅 및 해결 방법을 정리해 주세요.", "enable_thinking": True},
    {"bucket": "ko_pi_code", "prompt": "SQLite WAL 모드를 활용해 재시도, 지수 백오프, 데드레터 큐를 지원하는 간단한 파이썬 작업 큐를 구현해 주세요.", "enable_thinking": False},
    {"bucket": "ko_pi_code", "prompt": "Rust 표준 라이브러리만 사용하여 디렉터리를 재귀 탐색하며 특정 문자열을 병렬 검색해 `파일경로:줄번호:내용` 형식으로 출력하는 CLI 도구를 작성해 주세요.", "enable_thinking": True},
    {"bucket": "ko_pi_code", "prompt": "리눅스 컨테이너에서 Go 웹 서버의 힙 프로파일은 200MB로 일정한데 RSS가 계속 올라가 OOMKill 되는 이유와 원인을 검증하는 명령어들을 알려주세요.", "enable_thinking": True},
    {"bucket": "ko_pi_code", "prompt": "Git unified diff를 표준 입력으로 받아 변경된 파이썬 함수 목록을 JSON으로 추출하는 스크립트를 작성해 주세요.", "enable_thinking": False},
    {"bucket": "ko_pi_code", "prompt": "추측적 디코딩(Speculative Decoding)에서 드래프트 모델의 수락률을 높이기 위해 온폴리시 증류(on-policy distillation)와 JSD 손실 함수를 사용하는 이유를 수학적으로 설명해 주세요.", "enable_thinking": True},
    # Korean reasoning & technical explanations
    {"bucket": "ko_reasoning", "prompt": "Mixture-of-Experts(MoE) 모델에서 총 256개 전문가 중 토큰당 상위 8개를 활성화할 때, 배치 크기 B=1, 2, 5, 16에 대해 활성화되는 고유 전문가 수의 기댓값을 유도하고 추론 대역폭 관점에서 해석해 주세요.", "enable_thinking": True},
    {"bucket": "ko_reasoning", "prompt": "FlashAttention이 N×N 어텐션 행렬을 HBM에 저장하지 않고도 정확한 소프트맥스를 계산할 수 있는 원리(온라인 소프트맥스 재스케일링과 타일링)를 단계별로 설명해 주세요.", "enable_thinking": False},
    {"bucket": "ko_reasoning", "prompt": "TCP CUBIC과 TCP BBR 혼잡 제어 알고리즘의 동작 방식, 버퍼블로트 대응, 그리고 동일 큐를 공유할 때의 공정성 문제를 비교 분석해 주세요.", "enable_thinking": False},
    {"bucket": "ko_reasoning", "prompt": "분산 합의 알고리즘 Raft에서 리더 선출, 로그 복제, 그리고 Figure 8 문제(이전 term 로그 엔트리를 단순 과반수로 커밋하면 안 되는 이유)를 명확히 설명해 주세요.", "enable_thinking": True},
    {"bucket": "ko_reasoning", "prompt": "BPE 토크나이저가 UTF-8 바이트 폴백을 처리하는 방식과, 한국어 텍스트가 영어에 비해 토큰 수가 더 많이 나오는 구조적 이유 및 개선 전략을 설명해 주세요.", "enable_thinking": False},
    # Korean prose / practical writing (thinking OFF)
    {"bucket": "ko_prose", "prompt": "사내 기술 블로그에 올릴 글로, 로컬 Mac 환경에서 대규모 언어 모델 추론 속도를 2배 가까이 끌어올린 최적화 여정을 흥미롭고 읽기 쉽게 4개 문단으로 작성해 주세요.", "enable_thinking": False, "force_thinking": False},
    {"bucket": "ko_prose", "prompt": "고객사 담당자에게 데이터베이스 마이그레이션 일정이 이틀 연기되었음을 정중하게 안내하고, 새로운 점검 일정과 보상 방안을 제시하는 비즈니스 이메일을 한국어로 작성해 주세요.", "enable_thinking": False, "force_thinking": False},
    {"bucket": "ko_prose", "prompt": "한국의 사계절 중 가을에 걷기 좋은 서울 근교 산책 코스 세 곳을 추천하고, 각 코스의 특징과 추천 시간대를 자연스러운 에세이 스타일로 소개해 주세요.", "enable_thinking": False, "force_thinking": False},
    {"bucket": "ko_prose", "prompt": "신입 백엔드 개발자를 위한 코드 리뷰 체크리스트 10가지를 실무 예시와 함께 깔끔하게 정리해 주세요.", "enable_thinking": False, "force_thinking": False},
    {"bucket": "ko_prose", "prompt": "원격 근무 팀이 비동기 커뮤니케이션을 잘하기 위해 지켜야 할 핵심 원칙 5가지를 구체적인 상황 예시와 함께 설명해 주세요.", "enable_thinking": False, "force_thinking": False},
]


def make_translate_prompt(
    src: str,
    dst: str,
    text: str,
    rng: random.Random,
) -> Dict[str, Any]:
    """Create a non-thinking translation prompt matching PROFILE=translate (+ natural paraphrases)."""
    use_exact_ui = rng.random() < 0.78
    # Mix PROFILE=translate sampling (temp=0.7, top_p=0.8) and general sampling (1.0, 0.95)
    if rng.random() < 0.55:
        temp, top_p = 0.7, 0.8
    else:
        temp, top_p = 1.0, 0.95

    if use_exact_ui:
        sys_p = rng.choice(TRANSLATE_SYS_PARAPHRASES)
        user_p = f"Translate from {LANG_NAME[src]} to {LANG_NAME[dst]}:\n{text}"
    else:
        if dst == "KO":
            sys_p = ""
            templates = [
                f"다음 { '영어' if src == 'EN' else '스페인어' } 문장을 자연스러운 한국어로 번역해 주세요. 번역 결과만 출력하세요.\n\n{text}",
                f"아래 텍스트를 원문의 뉘앙스를 살려 한국어로 번역해 주세요:\n{text}",
                f"Translate into natural Korean (output only the Korean translation):\n{text}",
            ]
            user_p = rng.choice(templates)
        elif dst == "EN":
            sys_p = ""
            templates = [
                f"다음 문장을 자연스러운 영어로 번역해 주세요. 번역문만 출력하세요.\n\n{text}",
                f"Translate the following {LANG_NAME[src]} text into natural English:\n{text}",
            ]
            user_p = rng.choice(templates)
        else:  # ES
            sys_p = ""
            templates = [
                f"다음 문장을 자연스러운 스페인어로 번역해 주세요. 번역문만 출력하세요.\n\n{text}",
                f"Translate the following {LANG_NAME[src]} text into natural Spanish (output only the translation):\n{text}",
            ]
            user_p = rng.choice(templates)

    rec: Dict[str, Any] = {
        "prompt": user_p,
        "bucket": f"translate_{src.lower()}_{dst.lower()}",
        "enable_thinking": False,
        "force_thinking": False,
        "temperature": temp,
        "top_p": top_p,
    }
    if sys_p:
        rec["system"] = sys_p
    return rec


# ---------------------------------------------------------------------------
# HuggingFace dataset streamers
# ---------------------------------------------------------------------------

def stream_aihub_koen(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("traintogpb/aihub-koen-translation-integrated-large-10m", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)
    for row in ds:
        ko = (row.get("ko") or "").strip()
        en = (row.get("en") or "").strip()
        if 15 <= len(ko) <= 500 and 20 <= len(en) <= 800 and hangul_ratio(ko) >= 0.35:
            yield en, ko


def stream_wiki_parallel_koen(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("lemon-mint/korean_english_parallel_wiki_augmented_v1", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=4000)
    for row in ds:
        score = float(row.get("score") or 0.0)
        if score < 0.80:
            continue
        en = (row.get("english") or "").strip()
        ko = (row.get("korean") or "").strip()
        if 40 <= len(en) <= 1500 and 25 <= len(ko) <= 1000 and hangul_ratio(ko) >= 0.30:
            yield en, ko


def stream_es_sources(seed: int) -> Iterator[str]:
    from datasets import load_dataset
    # Mix Spanish Wikipedia paragraphs and OPUS-100 conversational Spanish sentences
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
    ds_wiki = ds_wiki.shuffle(seed=seed, buffer_size=2000)
    ds_opus = load_dataset("Helsinki-NLP/opus-100", "en-es", split="train", streaming=True)
    ds_opus = ds_opus.shuffle(seed=seed + 17, buffer_size=3000)
    it_w = iter(ds_wiki)
    it_o = iter(ds_opus)
    idx = 0
    while True:
        idx += 1
        if idx % 3 != 0:
            # Wikipedia paragraph
            try:
                row = next(it_w)
            except StopIteration:
                break
            text = (row.get("text") or "").strip()
            paras = [p.strip() for p in text.split("\n") if 80 <= len(p.strip()) <= 700]
            if paras:
                yield paras[0]
        else:
            # Conversational 1-3 sentences from opus-100
            buf: List[str] = []
            for _ in range((idx % 3) + 1):
                try:
                    row = next(it_o)
                except StopIteration:
                    break
                es = ((row.get("translation") or {}).get("es") or "").strip()
                if 25 <= len(es) <= 220 and not es.startswith("-"):
                    buf.append(es)
            if buf:
                yield " ".join(buf)


def stream_ko_code(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("nayohan/evol-instruct-code-80k-v1-ko", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=3000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        out = (row.get("output") or "").strip()
        if 25 <= len(instr) <= 2000 and len(out) >= 60 and hangul_ratio(instr) >= 0.15:
            yield instr, out


def stream_evol_ko(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("FreedomIntelligence/evol-instruct-korean", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=3000)
    for row in ds:
        conv = row.get("conversations")
        if not isinstance(conv, list) or len(conv) < 2:
            continue
        u, a = "", ""
        for turn in conv:
            role = (turn.get("from") or turn.get("role") or "").lower()
            val = (turn.get("value") or turn.get("content") or "").strip()
            if role in ("human", "user") and not u:
                u = val
            elif role in ("gpt", "assistant") and u and not a:
                a = val
                break
        if 20 <= len(u) <= 2000 and len(a) >= 60 and hangul_ratio(u) >= 0.25:
            yield u, a


def stream_ko_ultrafeedback(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("maywell/ko_Ultrafeedback_binarized", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=3000)
    for row in ds:
        p = (row.get("prompt") or "").strip()
        a = (row.get("chosen") or "").strip()
        if 20 <= len(p) <= 2000 and len(a) >= 80 and hangul_ratio(p) >= 0.25:
            yield p, a


def stream_ko_orca_math(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("kuotient/orca-math-korean-dpo-pairs", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=3000)
    for row in ds:
        q = (row.get("question") or "").strip()
        a = (row.get("chosen") or "").strip()
        if 20 <= len(q) <= 1500 and len(a) >= 40 and hangul_ratio(q) >= 0.25:
            yield q, a


def stream_ko_openorca(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("kyujinpy/KOR-OpenOrca-Platypus-v3", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=3000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        p = f"{instr}\n\n{inp}".strip() if inp else instr
        if 20 <= len(p) <= 2000 and len(out) >= 60 and hangul_ratio(p) >= 0.25:
            yield p, out


def stream_ko_alpaca(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("beomi/KoAlpaca-v1.1a", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=3000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        out = (row.get("output") or "").strip()
        if 15 <= len(instr) <= 1200 and len(out) >= 60 and hangul_ratio(instr) >= 0.30:
            yield instr, out


def stream_ko_webtext(seed: int) -> Iterator[str]:
    from datasets import load_dataset
    ds = load_dataset("HAERAE-HUB/KOREAN-WEBTEXT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) >= 250 and hangul_ratio(text[:500]) >= 0.35:
            yield text[:8000]


def stream_ko_wiki(seed: int) -> Iterator[Tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.ko", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if title and len(text) >= 300 and hangul_ratio(text[:500]) >= 0.35:
            yield title, text[:8000]


# ---------------------------------------------------------------------------
# Main staging logic
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V3 Korean + multilingual prompts & off-policy corpus locally.")
    ap.add_argument("--out-dir", type=str, default="bench/mtp-distill-v3-ko/staged")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--offpolicy-tokens", type=int, default=4_600_000, help="Target Korean off-policy tokens (default: 4.6M)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    t_all = time.time()

    prompts: List[Dict[str, Any]] = []
    seen_p: set[int] = set()
    bucket_counts: Dict[str, int] = {}

    def add_prompt(rec: Dict[str, Any]) -> bool:
        key = hash(rec["prompt"][:220])
        if key in seen_p:
            return False
        seen_p.add(key)
        prompts.append(rec)
        b = rec["bucket"]
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
        return True

    # 0. Built-in high-signal Korean prompts
    for rec in BUILTIN_KO_PROMPTS:
        add_prompt(dict(rec))

    offpolicy_docs: List[Dict[str, Any]] = []
    offpolicy_toks_by_bucket: Dict[str, int] = {}

    def add_offpolicy(text: str, bucket: str, source: str) -> int:
        nt = est_multilingual_tokens(text)
        offpolicy_docs.append({"text": text, "bucket": bucket, "source": source, "est_tokens": nt})
        offpolicy_toks_by_bucket[bucket] = offpolicy_toks_by_bucket.get(bucket, 0) + nt
        return nt

    # 1. Parallel EN-KO from AIHub 10M + Wiki Parallel -> BOTH translation prompts AND off-policy parallel docs
    print("[stage] 1/7 Streaming AIHub EN-KO (translation prompts + off-policy parallel)...", flush=True)
    t0 = time.time()
    aihub_en_buf: List[str] = []
    aihub_ko_buf: List[str] = []
    n_en_ko_p = 0
    n_ko_en_p = 0
    n_ko_es_p = 0
    off_trans_toks = 0
    off_trans_target = int(args.offpolicy_tokens * 0.34)  # ~1.55M tok of clean parallel translation!

    try:
        for idx, (en, ko) in enumerate(stream_aihub_koen(args.seed + 1)):
            # Pack 1..4 sentences into realistic short / medium / paragraph translation units
            aihub_en_buf.append(en)
            aihub_ko_buf.append(ko)
            pack_len = [1, 2, 3, 4][idx % 4]
            if len(aihub_en_buf) < pack_len:
                continue
            en_blk = " ".join(aihub_en_buf)
            ko_blk = " ".join(aihub_ko_buf)
            aihub_en_buf.clear()
            aihub_ko_buf.clear()

            if n_en_ko_p < 3200:
                if add_prompt(make_translate_prompt("EN", "KO", en_blk, rng)):
                    n_en_ko_p += 1
            elif n_ko_en_p < 1800:
                if add_prompt(make_translate_prompt("KO", "EN", ko_blk, rng)):
                    n_ko_en_p += 1
            elif n_ko_es_p < 1500:
                if add_prompt(make_translate_prompt("KO", "ES", ko_blk, rng)):
                    n_ko_es_p += 1
            elif off_trans_toks < int(off_trans_target * 0.65):
                # Alternating EN->KO (70%) and KO->EN (30%) off-policy exact non-thinking format
                if rng.random() < 0.70:
                    doc = fmt_qwen_nothink(f"Translate from English to Korean:\n{en_blk}", ko_blk, TRANSLATE_SYS_PROMPT)
                    off_trans_toks += add_offpolicy(doc, "off_translate_en_ko", "aihub_koen")
                else:
                    doc = fmt_qwen_nothink(f"Translate from Korean to English:\n{ko_blk}", en_blk, TRANSLATE_SYS_PROMPT)
                    off_trans_toks += add_offpolicy(doc, "off_translate_ko_en", "aihub_koen")
            else:
                break
    except Exception as e:
        print(f"[stage] WARN aihub_koen stopped early: {e}", file=sys.stderr, flush=True)
    print(f"[stage] AIHub done in {time.time()-t0:.1f}s: en_ko={n_en_ko_p}, ko_en={n_ko_en_p}, ko_es={n_ko_es_p}, off_tok={off_trans_toks:,}", flush=True)

    # 2. Wiki Parallel EN-KO (longer multi-sentence technical/encyclopedic paragraphs!)
    print("[stage] 2/7 Streaming Wiki Parallel EN-KO...", flush=True)
    t0 = time.time()
    wp_en_ko, wp_ko_en = 0, 0
    try:
        for en, ko in stream_wiki_parallel_koen(args.seed + 2):
            if wp_en_ko < 1500:
                if add_prompt(make_translate_prompt("EN", "KO", en, rng)):
                    wp_en_ko += 1
            elif wp_ko_en < 800:
                if add_prompt(make_translate_prompt("KO", "EN", ko, rng)):
                    wp_ko_en += 1
            elif off_trans_toks < off_trans_target:
                if rng.random() < 0.75:
                    doc = fmt_qwen_nothink(f"Translate from English to Korean:\n{en}", ko, TRANSLATE_SYS_PROMPT)
                    off_trans_toks += add_offpolicy(doc, "off_translate_en_ko", "wiki_parallel_koen")
                else:
                    doc = fmt_qwen_nothink(f"Translate from Korean to English:\n{ko}", en, TRANSLATE_SYS_PROMPT)
                    off_trans_toks += add_offpolicy(doc, "off_translate_ko_en", "wiki_parallel_koen")
            else:
                break
    except Exception as e:
        print(f"[stage] WARN wiki_parallel stopped early: {e}", file=sys.stderr, flush=True)
    print(f"[stage] Wiki parallel done in {time.time()-t0:.1f}s: en_ko={wp_en_ko}, ko_en={wp_ko_en}, off_tok={off_trans_toks:,}", flush=True)

    # 3. Spanish sources -> ES->KO (2000) + ES->EN (500) + EN->ES via AIHub? Let's do ES->KO + ES->EN
    print("[stage] 3/7 Streaming Spanish sources for ES->KO & ES->EN...", flush=True)
    t0 = time.time()
    n_es_ko, n_es_en = 0, 0
    try:
        for es_text in stream_es_sources(args.seed + 3):
            if n_es_ko < 2200:
                if add_prompt(make_translate_prompt("ES", "KO", es_text, rng)):
                    n_es_ko += 1
            elif n_es_en < 600:
                if add_prompt(make_translate_prompt("ES", "EN", es_text, rng)):
                    n_es_en += 1
            else:
                break
    except Exception as e:
        print(f"[stage] WARN es_sources stopped early: {e}", file=sys.stderr, flush=True)
    print(f"[stage] Spanish sources done in {time.time()-t0:.1f}s: es_ko={n_es_ko}, es_en={n_es_en}", flush=True)

    # 4. Korean Coding (nayohan/evol-instruct-code-80k-v1-ko)
    print("[stage] 4/7 Streaming Korean coding (evol-instruct-code-80k-v1-ko)...", flush=True)
    t0 = time.time()
    n_code_p = 0
    off_code_toks = 0
    off_code_target = int(args.offpolicy_tokens * 0.22)  # ~1.0M tok
    try:
        for instr, out in stream_ko_code(args.seed + 4):
            if n_code_p < 6000:
                if add_prompt({"prompt": instr, "bucket": "ko_code", "enable_thinking": True if (n_code_p % 3 != 0) else False}):
                    n_code_p += 1
            elif off_code_toks < off_code_target:
                doc = fmt_qwen_nothink(instr, out)
                off_code_toks += add_offpolicy(doc, "off_ko_code", "evol_code_ko")
            else:
                break
    except Exception as e:
        print(f"[stage] WARN ko_code stopped early: {e}", file=sys.stderr, flush=True)
    print(f"[stage] Korean coding done in {time.time()-t0:.1f}s: prompts={n_code_p}, off_tok={off_code_toks:,}", flush=True)

    # 5. Korean Chat / Instructions / Reasoning
    print("[stage] 5/7 Streaming Korean chat / reasoning / Q&A...", flush=True)
    off_chat_toks = 0
    off_chat_target = int(args.offpolicy_tokens * 0.22)  # ~1.0M tok
    chat_sources = [
        ("ko_ultrafeedback", stream_ko_ultrafeedback, 3200, int(off_chat_target * 0.40), None),
        ("evol_ko",          stream_evol_ko,          2800, int(off_chat_target * 0.35), None),
        ("ko_orca_math",     stream_ko_orca_math,     2200, 0,                           True),
        ("ko_openorca",      stream_ko_openorca,      1800, 0,                           None),
        ("ko_alpaca",        stream_ko_alpaca,        1800, int(off_chat_target * 0.25), False),
    ]
    for s_idx, (sname, fn, p_quota, o_quota, pref_think) in enumerate(chat_sources):
        t0 = time.time()
        got_p, got_o = 0, 0
        try:
            for u, a in fn(args.seed + 10 + s_idx):
                if got_p < p_quota:
                    rec: Dict[str, Any] = {"prompt": u, "bucket": sname}
                    if pref_think is not None:
                        rec["enable_thinking"] = pref_think
                    if add_prompt(rec):
                        got_p += 1
                elif got_o < o_quota:
                    doc = fmt_qwen_nothink(u, a)
                    nt = add_offpolicy(doc, f"off_{sname}", sname)
                    got_o += nt
                    off_chat_toks += nt
                else:
                    break
        except Exception as e:
            print(f"[stage] WARN {sname} stopped early: {e}", file=sys.stderr, flush=True)
        print(f"[stage] {sname} done in {time.time()-t0:.1f}s: prompts={got_p}, off_tok={got_o:,}", flush=True)

    # 6. Korean Prose / News / Encyclopedia (HAERAE KOREAN-WEBTEXT + ko.wikipedia)
    print("[stage] 6/7 Streaming Korean webtext & Wikipedia (direct prose + off-policy)...", flush=True)
    off_prose_toks = 0
    off_prose_target = int(args.offpolicy_tokens * 0.22)  # ~1.0M tok

    t0 = time.time()
    n_web_p, got_web_o = 0, 0
    web_templates = [
        "다음 한국어 글의 핵심 내용을 정리하고, 관련된 배경과 시사점을 자연스러운 한국어로 자세히 이어서 설명해 주세요:\n\n{excerpt}",
        "아래 글을 바탕으로 독자가 이해하기 쉽게 구조화된 한국어 해설 기사를 작성해 주세요:\n\n{excerpt}",
        "다음 글의 문체와 흐름을 살려 구체적인 예시와 함께 자연스럽게 이어서 작성해 주세요:\n\n{excerpt}",
    ]
    try:
        for idx, text in enumerate(stream_ko_webtext(args.seed + 20)):
            if n_web_p < 2600:
                excerpt = text[:380].strip()
                p = web_templates[idx % len(web_templates)].format(excerpt=excerpt)
                # 80% thinking OFF so direct Korean prose gets strong on-policy coverage
                rec = {"prompt": p, "bucket": "ko_webtext_prose", "enable_thinking": False}
                if idx % 5 != 0:
                    rec["force_thinking"] = False
                if add_prompt(rec):
                    n_web_p += 1
            elif got_web_o < int(off_prose_target * 0.60):
                nt = add_offpolicy(text, "off_ko_webtext", "haerae_webtext")
                got_web_o += nt
                off_prose_toks += nt
            else:
                break
    except Exception as e:
        print(f"[stage] WARN ko_webtext stopped early: {e}", file=sys.stderr, flush=True)
    print(f"[stage] ko_webtext done in {time.time()-t0:.1f}s: prompts={n_web_p}, off_tok={got_web_o:,}", flush=True)

    t0 = time.time()
    n_wiki_p, got_wiki_o = 0, 0
    wiki_templates = [
        "'{title}'에 대해 역사적 배경, 핵심 개념, 주요 특징을 중심으로 알기 쉽게 한국어로 자세히 설명해 주세요.",
        "'{title}'의 개념과 중요성을 비전공자도 이해할 수 있도록 구체적인 예시를 들어 한국어로 설명해 주세요.",
    ]
    try:
        for idx, (title, text) in enumerate(stream_ko_wiki(args.seed + 21)):
            if n_wiki_p < 2200:
                p = wiki_templates[idx % len(wiki_templates)].format(title=title)
                rec = {"prompt": p, "bucket": "ko_wiki_prose", "enable_thinking": False}
                if idx % 4 != 0:
                    rec["force_thinking"] = False
                if add_prompt(rec):
                    n_wiki_p += 1
            elif got_wiki_o < int(off_prose_target * 0.40):
                doc = f"# {title}\n\n{text}"
                nt = add_offpolicy(doc, "off_ko_wiki", "ko_wikipedia")
                got_wiki_o += nt
                off_prose_toks += nt
            else:
                break
    except Exception as e:
        print(f"[stage] WARN ko_wiki stopped early: {e}", file=sys.stderr, flush=True)
    print(f"[stage] ko_wiki done in {time.time()-t0:.1f}s: prompts={n_wiki_p}, off_tok={got_wiki_o:,}", flush=True)

    # 7. Shuffle & write gzipped outputs
    print("[stage] 7/7 Shuffling & writing compressed outputs...", flush=True)
    rng.shuffle(prompts)
    rng.shuffle(offpolicy_docs)

    prompts_path = os.path.join(args.out_dir, "ko_prompts_pool.jsonl.gz")
    off_path = os.path.join(args.out_dir, "ko_offpolicy_train.jsonl.gz")
    stats_path = os.path.join(args.out_dir, "v3_stage_stats.json")

    with gzip.open(prompts_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in prompts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with gzip.open(off_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in offpolicy_docs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t_all, 1),
        "prompts_total": len(prompts),
        "prompts_by_bucket": bucket_counts,
        "offpolicy_docs_total": len(offpolicy_docs),
        "offpolicy_est_tokens_total": sum(offpolicy_toks_by_bucket.values()),
        "offpolicy_est_tokens_by_bucket": offpolicy_toks_by_bucket,
        "prompts_gz_bytes": os.path.getsize(prompts_path),
        "offpolicy_gz_bytes": os.path.getsize(off_path),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(
        f"[stage] ALL DONE in {stats['elapsed_sec']}s!\n"
        f"  prompts:   {stats['prompts_total']:,} ({stats['prompts_gz_bytes']/1e6:.2f} MB) -> {prompts_path}\n"
        f"  offpolicy: {stats['offpolicy_docs_total']:,} docs (~{stats['offpolicy_est_tokens_total']:,} tok, "
        f"{stats['offpolicy_gz_bytes']/1e6:.2f} MB) -> {off_path}",
        flush=True,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
