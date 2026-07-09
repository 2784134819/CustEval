"""验证评估方案的有效性。从多个角度检验评分是否合理。"""

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


def load_data():
    with open(os.path.join(OUTPUT_DIR, "eval_results.json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    with open(os.path.join(DATA_DIR, "human_ref.json"), "r", encoding="utf-8") as f:
        human_refs = {r["id"]: r for r in json.load(f)}
    return results, human_refs


def check_1_annotator_alignment(results, human_refs):
    """验证1：评分是否与标注员备注的定性判断一致。"""
    negative_kw = ["答非所问", "推给了用户", "没有帮", "正确但没用",
                   "安抚不够", "没有主动", "没有查", "泛泛", "把责任"]
    positive_kw = ["处理得不错", "基本正确", "尚可", "可接受的", "正确"]

    neg_scores, pos_scores = [], []

    for r in results["results"]:
        ref = human_refs.get(r["case_id"], {})
        notes = ref.get("annotator_notes", "")
        if any(kw in notes for kw in negative_kw):
            neg_scores.append(r["total"])
        elif any(kw in notes for kw in positive_kw):
            pos_scores.append(r["total"])

    neg_mean = sum(neg_scores) / len(neg_scores) if neg_scores else 0
    pos_mean = sum(pos_scores) / len(pos_scores) if pos_scores else 0

    print("=" * 60)
    print("验证1：标注员情感一致性")
    print("=" * 60)
    print(f"  负面评价组 ({len(neg_scores)}条) 平均分: {neg_mean:.2f}")
    for r in results["results"]:
        ref = human_refs.get(r["case_id"], {})
        notes = ref.get("annotator_notes", "")
        if any(kw in notes for kw in negative_kw):
            print(f"    {r['case_id']}: {r['total']:.2f}  {notes[:80]}")
    print(f"  正面评价组 ({len(pos_scores)}条) 平均分: {pos_mean:.2f}")
    for r in results["results"]:
        ref = human_refs.get(r["case_id"], {})
        notes = ref.get("annotator_notes", "")
        if any(kw in notes for kw in positive_kw):
            print(f"    {r['case_id']}: {r['total']:.2f}  {notes[:80]}")

    diff = pos_mean - neg_mean
    ok = diff > 0.3
    print(f"\n  正面 - 负面 = {diff:+.2f} (预期 > 0.3)")
    print(f"  {'[PASS]' if ok else '[FAIL]'}: 评分方向与标注员判断{'一致' if ok else '不一致'}")
    return ok


def check_2_metric_discrimination(results):
    """验证2：各指标是否具备区分度。"""
    print("\n" + "=" * 60)
    print("验证2：指标区分度")
    print("=" * 60)

    metric_names = ["accuracy", "helpfulness", "tone", "hallucination"]
    labels = ["准确性", "有用性", "语气", "幻觉"]

    all_pass = True
    for m, label in zip(metric_names, labels):
        scores = [r["scores"][m]["score"] for r in results["results"]]
        unique = len(set(scores))
        mean = sum(scores) / len(scores)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)
        ok = unique >= 3 and variance > 0.2
        status = "[PASS] 有区分度" if ok else "[FAIL] 区分度不足"
        print(f"  {label}: {unique}个分数档, 方差={variance:.3f}  {status}")
        if not ok:
            all_pass = False
    return all_pass


def check_3_worst_case_validation(results):
    """验证3：最差3条评分是否合理。"""
    print("\n" + "=" * 60)
    print("验证3：最差 Case 合理性")
    print("=" * 60)

    sorted_r = sorted(results["results"], key=lambda r: r["total"])
    worst = sorted_r[:3]

    c20 = worst[0]
    c07 = worst[1]
    c03 = worst[2]

    checks = [
        (f"case_20 有用性={c20['scores']['helpfulness']['score']}（预期<=2, 答非所问）",
         c20["scores"]["helpfulness"]["score"] <= 2),
        (f"case_07 语气={c07['scores']['tone']['score']}（预期<=3, 情绪安抚不够）",
         c07["scores"]["tone"]["score"] <= 3),
        (f"case_03 有用性={c03['scores']['helpfulness']['score']}（预期<=3, 未主动帮查）",
         c03["scores"]["helpfulness"]["score"] <= 3),
    ]
    for desc, ok in checks:
        print(f"  {'[PASS]' if ok else '[FAIL]'} {desc}")
    return all(r for _, r in checks)


def check_4_coverage(results):
    """验证4：各指标分数档覆盖情况。"""
    print("\n" + "=" * 60)
    print("验证4：分数档位覆盖")
    print("=" * 60)

    metric_names = ["accuracy", "helpfulness", "tone", "hallucination"]
    labels = ["准确性", "有用性", "语气", "幻觉"]

    for m, label in zip(metric_names, labels):
        scores = [r["scores"][m]["score"] for r in results["results"]]
        used = sorted(set(scores))
        missing = [s for s in range(1, 6) if s not in used]
        print(f"  {label}: 用到{used}, 缺失{missing or '无'}")


def check_5_independence(results):
    """验证5：指标间独立性（不应完全重叠）。"""
    print("\n" + "=" * 60)
    print("验证5：指标独立性")
    print("=" * 60)

    metric_names = ["accuracy", "helpfulness", "tone", "hallucination"]
    labels = ["准确性", "有用性", "语气", "幻觉"]
    scores_dict = {
        m: [r["scores"][m]["score"] for r in results["results"]]
        for m in metric_names
    }

    def spearman(a, b):
        n = len(a)
        rank_a = {v: i for i, v in enumerate(sorted(set(a)))}
        rank_b = {v: i for i, v in enumerate(sorted(set(b)))}
        ra = [rank_a[v] for v in a]
        rb = [rank_b[v] for v in b]
        ma, mb = sum(ra) / n, sum(rb) / n
        num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
        den = (sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb)) ** 0.5
        return num / den if den else 0

    pairs = [("accuracy", "helpfulness"), ("accuracy", "tone"),
             ("helpfulness", "tone"), ("accuracy", "hallucination")]
    for m1, m2 in pairs:
        corr = spearman(scores_dict[m1], scores_dict[m2])
        note = ""
        if abs(corr) > 0.9:
            note = " [WARN] 高度相关，可能冗余"
        print(f"  {labels[metric_names.index(m1)]} vs {labels[metric_names.index(m2)]}: r={corr:.3f}{note}")


def main():
    results, human_refs = load_data()
    print("评估方案验证报告\n")

    c1 = check_1_annotator_alignment(results, human_refs)
    c2 = check_2_metric_discrimination(results)
    c3 = check_3_worst_case_validation(results)
    check_4_coverage(results)
    check_5_independence(results)

    print("\n" + "=" * 60)
    passed = sum([c1, c2, c3])
    print(f"核心验证: {passed}/3 通过")
    print("结论: 方案合格" if passed == 3 else "结论: 存在需改进的地方")


if __name__ == "__main__":
    main()
