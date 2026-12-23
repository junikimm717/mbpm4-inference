#!/usr/bin/env python3
"""English / Korean / Spanish low-context translation latency & quality benchmark."""
import argparse, json, statistics, time, urllib.request

SYS_PROMPT = (
    "You are a professional translator. Translate the user's text into the requested "
    "target language accurately and naturally, preserving tone, idioms, and register. "
    "Output ONLY the translation—no explanations, notes, or surrounding quotes."
)

# 18 realistic cases: 3 lengths/registers × 6 directions (EN↔KO, EN↔ES, KO↔ES)
CASES = [
    # EN -> KO
    ("en-ko-short", "EN", "KO", "Wait, don't jump the gun — let's sleep on it before we pull the trigger."),
    ("en-ko-tech",  "EN", "KO", "Our Metal kernel reduced register spills from 528 bytes to zero, cutting per-step latency by 10% at 32K context."),
    ("en-ko-para",  "EN", "KO", "We had to push the release back by two days because the payment webhook kept timing out under load. Once the retry queue is deployed tonight, we'll run a final canary check and notify customers in the morning."),
    # KO -> EN
    ("ko-en-short", "KO", "EN", "아 진짜 멘붕이네, 마감 10분 전에 작업하던 파일이 통째로 날아갔어."),
    ("ko-en-tech",  "KO", "EN", "이번 업데이트에서는 메모리 사용량을 30% 줄이고, 긴 문서를 처리할 때 응답 지연 시간이 늘어나지 않도록 구조를 개선했습니다."),
    ("ko-en-para",  "KO", "EN", "어제 회의에서 논의한 일정은 현실적으로 좀 빡빡한 것 같아요. 디자인 시안이 수요일 오후에나 나오는데 금요일 오전까지 개발과 QA를 다 끝내려면 우선순위를 다시 조정해야 할 것 같습니다."),
    # EN -> ES
    ("en-es-short", "EN", "ES", "Wait, don't jump the gun — let's sleep on it before we pull the trigger."),
    ("en-es-tech",  "EN", "ES", "Our Metal kernel reduced register spills from 528 bytes to zero, cutting per-step latency by 10% at 32K context."),
    ("en-es-para",  "EN", "ES", "We had to push the release back by two days because the payment webhook kept timing out under load. Once the retry queue is deployed tonight, we'll run a final canary check and notify customers in the morning."),
    # ES -> EN
    ("es-en-short", "ES", "EN", "No me tomes el pelo, ¿en serio cerraron el restaurante de la esquina después de treinta años?"),
    ("es-en-tech",  "ES", "EN", "El servicio de traducción debe priorizar la latencia de punta a punta y mantener un tono natural sin añadir explicaciones innecesarias."),
    ("es-en-para",  "ES", "EN", "Aunque el vuelo salió con media hora de retraso por la tormenta, logramos recuperar tiempo en el aire y aterrizamos justo antes de que cerraran la conexión hacia Madrid."),
    # KO -> ES
    ("ko-es-short", "KO", "ES", "오늘 날씨가 너무 좋아서 카페 테라스에서 아이스 아메리카노 한 잔 마시고 싶어."),
    ("ko-es-tech",  "KO", "ES", "이 모델은 별도의 사고 과정 없이 바로 번역을 출력할 때 첫 토큰 응답 속도가 가장 빠릅니다."),
    ("ko-es-para",  "KO", "ES", "다음 달에 바르셀로나로 출장을 가게 됐는데, 일정이 끝나고 이틀 정도 여유가 있어서 근교 소도시를 둘러보려고 해요. 현지인들이 자주 가는 식당 추천해 줄 수 있나요?"),
    # ES -> KO
    ("es-ko-short", "ES", "KO", "No me tomes el pelo, ¿en serio cerraron el restaurante de la esquina después de treinta años?"),
    ("es-ko-tech",  "ES", "KO", "El servicio de traducción debe priorizar la latencia de punta a punta y mantener un tono natural sin añadir explicaciones innecesarias."),
    ("es-ko-para",  "ES", "KO", "Aunque el vuelo salió con media hora de retraso por la tormenta, logramos recuperar tiempo en el aire y aterrizamos justo antes de que cerraran la conexión hacia Madrid."),
]

LANG_NAME = {"EN": "English", "KO": "Korean", "ES": "Spanish"}

def post(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--label", default="run")
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--thinking", choices=["server", "off", "high"], default="server")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--warmup", action="store_true", help="run 1 warmup call before timing")
    ap.add_argument("--out", default=None, help="write full per-case JSONL with translations")
    a = ap.parse_args()

    def run_one(cid, src, dst, text):
        payload = {
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": f"Translate from {LANG_NAME[src]} to {LANG_NAME[dst]}:\n{text}"},
            ],
            "max_tokens": 512,
            "seed": 42,
            "cache_prompt": not a.no_cache,
        }
        if a.temp is not None:
            payload["temperature"] = a.temp
        if a.top_p is not None:
            payload["top_p"] = a.top_p
        if a.thinking == "off":
            payload["reasoning_effort"] = "off"
        elif a.thinking == "high":
            payload["reasoning_effort"] = "high"

        t0 = time.perf_counter()
        res = post(a.url + "/v1/chat/completions", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        t = res["timings"]
        msg = res["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        return {
            "label": a.label, "id": cid, "src": src, "dst": dst,
            "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n", 0),
            "prompt_ms": round(t["prompt_ms"], 1),
            "gen_n": t["predicted_n"],
            "gen_ms": round(t["predicted_ms"], 1),
            "tg_tps": round(t["predicted_per_second"], 1),
            "total_ms": round(t["prompt_ms"] + t["predicted_ms"], 1),
            "wall_ms": round(wall_ms, 1),
            "draft_n": dn, "accepted": da,
            "accept_rate": round(da / dn, 3) if dn else None,
            "think_chars": len(reasoning),
            "out": content,
        }

    if a.warmup:
        run_one("warmup", "EN", "ES", "Hello world.")

    rows = []
    out_f = open(a.out, "w") if a.out else None
    for cid, src, dst, text in CASES:
        r = run_one(cid, src, dst, text)
        rows.append(r)
        if out_f:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if out_f:
        out_f.close()

    def agg(sub):
        tot_n = sum(x["gen_n"] for x in sub)
        tot_gen_ms = sum(x["gen_ms"] for x in sub)
        dn = sum(x["draft_n"] for x in sub)
        da = sum(x["accepted"] for x in sub)
        return {
            "n": len(sub),
            "med_ttft_ms": round(statistics.median(x["prompt_ms"] for x in sub), 1),
            "mean_ttft_ms": round(statistics.mean(x["prompt_ms"] for x in sub), 1),
            "med_total_ms": round(statistics.median(x["total_ms"] for x in sub), 1),
            "mean_total_ms": round(statistics.mean(x["total_ms"] for x in sub), 1),
            "tg_tps": round(1000.0 * tot_n / max(tot_gen_ms, 1e-6), 1),
            "accept_pct": round(100.0 * da / dn, 1) if dn else 0.0,
            "gen_toks": tot_n,
            "think_cases": sum(1 for x in sub if x["think_chars"] > 0),
        }

    summary = {
        "label": a.label,
        "all": agg(rows),
        "by_dst": {d: agg([x for x in rows if x["dst"] == d]) for d in ("EN", "KO", "ES")},
        "by_len": {
            k: agg([x for x in rows if x["id"].endswith("-" + k)])
            for k in ("short", "tech", "para")
        },
    }
    print(json.dumps(summary, ensure_ascii=False))

if __name__ == "__main__":
    main()
