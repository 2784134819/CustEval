"""评估报告生成器。读取 eval_results.json，输出 Markdown 格式报告。"""

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RESULTS_PATH = os.path.join(OUTPUT_DIR, "eval_results.json")
REPORT_PATH = os.path.join(OUTPUT_DIR, "report.md")

METRIC_LABELS = {
    "accuracy": "准确性",
    "helpfulness": "有用性",
    "tone": "语气适宜度",
    "hallucination": "幻觉控制",
}


def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_report(data):
    report = []
    report.append("# 客服自动回复质量评估报告\n")

    results = data["results"]
    overall = data["overall"]
    metric_names = list(METRIC_LABELS.keys())

    # 一、整体得分
    report.append("## 一、整体得分\n")
    report.append("| 指标 | 均值 | 最低分 | 最高分 |")
    report.append("|------|------|--------|--------|")
    for m in metric_names:
        o = overall[m]
        report.append(f"| {METRIC_LABELS[m]} | {o['mean']:.2f} | {o['min']} | {o['max']} |")
    report.append(f"| **综合均分** | **{overall['total_mean']:.2f}** | | |")
    report.append("")

    # 二、各指标分布
    report.append("## 二、各指标得分分布\n")
    for m in metric_names:
        scores = sorted([r["scores"][m]["score"] for r in results])
        dist = _distribution(scores)
        report.append(f"### {METRIC_LABELS[m]}（均值 {overall[m]['mean']:.2f}）\n")
        report.append("```")
        report.append(_bar_chart(dist))
        report.append("```\n")
        parts = [f"{s}分: {cnt}条" for s, cnt in sorted(dist.items()) if cnt > 0]
        report.append(" | ".join(parts) + "\n")

    # 三、排名
    report.append("## 三、得分排名\n")
    sorted_results = sorted(results, key=lambda r: r["total"])
    report.append("| 排名 | Case | 总分 | 准确性 | 有用性 | 语气 | 幻觉 |")
    report.append("|------|------|------|--------|--------|------|------|")
    for rank, r in enumerate(sorted_results, 1):
        s = r["scores"]
        report.append(
            f"| {rank} | {r['case_id']} | {r['total']:.2f} | "
            f"{s['accuracy']['score']} | {s['helpfulness']['score']} | "
            f"{s['tone']['score']} | {s['hallucination']['score']} |"
        )
    report.append("")

    # 四、最差 3 条
    report.append("## 四、最差 3 条 Case 详细分析\n")
    worst = sorted_results[:3]
    for rank, r in enumerate(worst, 1):
        report.append(f"### {rank}. {r['case_id']}（总分: {r['total']:.2f}）\n")
        report.append(f"**用户问题：** {r['user_question']}\n")
        report.append(f"**自动回复：** {r['auto_reply']}\n")
        report.append("**各指标评分：**\n")
        for m in metric_names:
            s = r["scores"][m]
            report.append(f"- {METRIC_LABELS[m]}（{s['score']}分）：{s['reason']}")
        report.append("")

    # 五、典型案例
    report.append("## 五、各指标典型案例\n")
    for m in metric_names:
        best = max(results, key=lambda r: r["scores"][m]["score"])
        worst_case = min(results, key=lambda r: r["scores"][m]["score"])
        report.append(f"### {METRIC_LABELS[m]}\n")
        report.append(f"- **最高分**（{best['scores'][m]['score']}分）: {best['case_id']}")
        report.append(f"  - 用户问题：{best['user_question']}")
        report.append(f"  - 理由：{best['scores'][m]['reason']}")
        report.append(f"- **最低分**（{worst_case['scores'][m]['score']}分）: {worst_case['case_id']}")
        report.append(f"  - 用户问题：{worst_case['user_question']}")
        report.append(f"  - 理由：{worst_case['scores'][m]['reason']}")
        report.append("")

    report.append(f"---\n*评估模式: {data['evaluation_mode']}*")

    report_text = "\n".join(report)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"报告已生成: {REPORT_PATH}")
    return report_text


def _distribution(scores):
    dist = {}
    for s in sorted(set(scores)):
        dist[s] = scores.count(s)
    return dist


def _bar_chart(dist):
    lines = []
    max_count = max(dist.values()) if dist else 1
    for s in sorted(dist.keys()):
        bar_len = int(dist[s] / max_count * 20)
        bar = "#" * bar_len
        lines.append(f"{s}分 [{bar:<20}] {dist[s]}")
    return "\n".join(lines)


def main():
    if not os.path.exists(RESULTS_PATH):
        print(f"错误: 找不到 {RESULTS_PATH}，请先运行 eval_pipeline.py")
        sys.exit(1)
    data = load_results()
    report = generate_report(data)
    print("\n=== 报告预览 ===\n")
    print(report)


if __name__ == "__main__":
    main()
