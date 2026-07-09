"""客服自动回复质量评估流水线。支持 --mock（默认）和 --real 两种模式。"""

import json
import sys
import os

from eval_prompts import build_eval_prompt, mock_evaluate, METRIC_DEFINITIONS

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

AUTO_REPLIES_PATH = os.path.join(DATA_DIR, "auto_replies.json")
HUMAN_REF_PATH = os.path.join(DATA_DIR, "human_ref.json")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "eval_results.json")


def load_data():
    with open(AUTO_REPLIES_PATH, "r", encoding="utf-8") as f:
        auto_replies = json.load(f)
    with open(HUMAN_REF_PATH, "r", encoding="utf-8") as f:
        human_refs = json.load(f)
    ref_map = {item["id"]: item for item in human_refs}
    return auto_replies, ref_map


def evaluate_with_llm(case, ref_data):
    """使用真实 LLM API 评估单条 case。"""
    prompt = build_eval_prompt(
        case["user_question"],
        case["auto_reply"],
        ref_data["human_reference"],
        ref_data["annotator_notes"],
    )
    response = _call_llm_api(prompt)
    return _parse_llm_response(response)


def _call_llm_api(prompt):
    """调用 LLM API。需要设置环境变量。"""
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("请设置 ANTHROPIC_API_KEY 或 OPENAI_API_KEY 环境变量")

    if os.environ.get("ANTHROPIC_API_KEY"):
        return _call_anthropic(prompt, api_key)
    else:
        return _call_openai(prompt, api_key)


def _call_anthropic(prompt, api_key):
    import urllib.request
    import urllib.error

    body = json.dumps({
        "model": "claude-sonnet-4-6",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["content"][0]["text"]
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else ""
        raise RuntimeError(f"API 错误 {e.code}: {error_body}")


def _call_openai(prompt, api_key):
    import urllib.request
    import urllib.error

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    body = json.dumps({
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o"),
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else ""
        raise RuntimeError(f"API 错误 {e.code}: {error_body}")


def _parse_llm_response(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(text)


def compute_totals(results):
    for r in results:
        scores = [r["scores"][m]["score"] for m in METRIC_DEFINITIONS]
        r["total"] = round(sum(scores) / len(scores), 2)
    return results


def run(mock=True):
    auto_replies, ref_map = load_data()
    results = []

    for i, case in enumerate(auto_replies):
        case_id = case["id"]
        ref = ref_map.get(case_id, {})
        print(f"[{i + 1:2d}/20] 评估 {case_id}...", end=" ", flush=True)

        if mock:
            scores = mock_evaluate(
                case["user_question"],
                case["auto_reply"],
                ref.get("human_reference", ""),
                ref.get("annotator_notes", ""),
            )
        else:
            scores = evaluate_with_llm(case, ref)

        avg = sum(s["score"] for s in scores.values()) / len(scores)
        print(f"总分={avg:.1f}")

        results.append({
            "case_id": case_id,
            "user_question": case["user_question"],
            "auto_reply": case["auto_reply"],
            "scores": scores,
        })

    results = compute_totals(results)

    output = {
        "evaluation_mode": "mock" if mock else "llm",
        "metrics": {
            k: {"name": v["name"], "definition": v["definition"]}
            for k, v in METRIC_DEFINITIONS.items()
        },
        "results": results,
        "overall": _compute_overall(results),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n评估完成，结果已保存至 {OUTPUT_PATH}")

    return output


def _compute_overall(results):
    metric_names = list(METRIC_DEFINITIONS.keys())
    overall = {}
    for m in metric_names:
        scores = [r["scores"][m]["score"] for r in results]
        overall[m] = {
            "mean": round(sum(scores) / len(scores), 2),
            "min": min(scores),
            "max": max(scores),
        }
    overall["total_mean"] = round(
        sum(overall[m]["mean"] for m in metric_names) / len(metric_names), 2
    )
    return overall


if __name__ == "__main__":
    use_mock = "--real" not in sys.argv
    mode_label = "Mock" if use_mock else "LLM API"
    print(f"=== 客服自动回复质量评估流水线 ===\n模式: {mode_label}\n")
    run(mock=use_mock)
