"""评估指标定义和评分 Prompt 模板。支持 LLM-as-Judge 和 Mock 两种模式。"""

# ============================================================
# 评分指标定义（1-5 分制）
# ============================================================

METRIC_DEFINITIONS = {
    "accuracy": {
        "name": "准确性 (Accuracy)",
        "question": '"准确"是什么意思？怎么量化？',
        "definition": "回复提供的信息是否与事实一致，是否与人工参考回复的核心信息匹配，是否存在事实性错误。",
        "rubric": {
            5: "完全正确，信息与人工参考一致，无任何事实错误或遗漏关键信息",
            4: "基本正确，有轻微不精确或遗漏非关键细节，但不会误导用户",
            3: "部分正确，遗漏了重要信息或表述不够精确，用户可能仍需进一步确认",
            2: "存在明显事实错误或关键信息缺失，可能误导用户",
            1: "信息严重错误或与用户问题无关，完全无参考价值",
        },
    },
    "helpfulness": {
        "name": "有用性 (Helpfulness)",
        "question": '"有用"是什么意思？怎么量化？',
        "definition": "回复是否直接解决用户问题，是否提供可操作的具体指导，是否体现主动服务意识（而非将责任推回给用户）。",
        "rubric": {
            5: "直接解决用户核心诉求，提供具体可操作的方案，主动为用户代办或深入追问关键信息",
            4: "给出有效指导且方向正确，但未完全解决（如未追问具体订单号等关键信息来进一步处理）",
            3: "提供了相关信息但让用户自己去操作，未体现主动服务意识",
            2: "回复泛泛而谈，仅给出通用建议或把问题推回给用户自行解决",
            1: "完全无帮助，答非所问或重复用户已知信息",
        },
    },
    "tone": {
        "name": "语气适宜度 (Tone)",
        "question": '"语气好"是什么意思？怎么量化？',
        "definition": "回复的语气是否适合用户当前的情绪状态（如愤怒、焦虑、困惑），是否表达了共情和关怀。",
        "rubric": {
            5: "温暖共情，充分识别并回应了用户的情绪，语气真诚且令人舒适",
            4: "礼貌得体，有基本的道歉/感谢，语气友好",
            3: "语气中性、模板化，既无冒犯也缺乏温度",
            2: "语气生硬或机械，完全忽视用户情绪（如愤怒/焦虑场景无安抚）",
            1: "语气不当，可能激怒用户或让用户感到被敷衍",
        },
    },
    "hallucination": {
        "name": "幻觉控制 (Hallucination)",
        "question": '"不瞎编"是什么意思？怎么量化？',
        "definition": "回复是否编造了不存在的信息、功能、政策或数据。评估回复中每个具体断言的可验证性。",
        "rubric": {
            5: "所有陈述都有依据，未编造任何内容，不确定的地方使用了恰当的限定词",
            4: "基本属实，存在极个别模糊表述但不会造成误解",
            3: "存在未经证实的推测或模糊承诺（如'会反馈给相关部门'但未说明具体机制）",
            2: "明显编造了不存在的功能、数据或承诺，可能误导用户",
            1: "严重虚构信息，可能对用户造成实质性损害",
        },
    },
}

# ============================================================
# LLM 评分 Prompt 模板
# ============================================================


def build_eval_prompt(user_question, auto_reply, human_reference, annotator_notes):
    """构建单条 case 的完整评估 prompt（一次评估 4 个指标）。"""
    rubric_text = _build_rubric_text()
    return f"""你是一个客服质量评估专家。请根据以下评分标准，对客服自动回复进行质量评估。

{rubric_text}

---

## 待评估数据

**用户问题：**
{user_question}

**自动回复（待评估）：**
{auto_reply}

**人工参考回复（用于对比）：**
{human_reference}

**标注员备注（供参考）：**
{annotator_notes}

---

请以 JSON 格式返回四个指标的评分（1-5 整数）及简要理由：

```json
{{{{
  "accuracy":    {{{{ "score": <1-5>, "reason": "<一句话理由>" }}}},
  "helpfulness": {{{{ "score": <1-5>, "reason": "<一句话理由>" }}}},
  "tone":        {{{{ "score": <1-5>, "reason": "<一句话理由>" }}}},
  "hallucination": {{{{ "score": <1-5>, "reason": "<一句话理由>" }}}}
}}}}
```

只返回 JSON，不要其他内容。"""


def _build_rubric_text():
    parts = []
    for key, meta in METRIC_DEFINITIONS.items():
        rubric_lines = [
            f"  - {s}分：{desc}" for s, desc in sorted(meta["rubric"].items(), reverse=True)
        ]
        parts.append(
            f"### {meta['name']}\n定义：{meta['definition']}\n" + "\n".join(rubric_lines)
        )
    return "\n\n".join(parts)


# ============================================================
# Mock 评估器：基于 annotator_notes 和回复内容的关键词分析
# ============================================================


def mock_evaluate(user_question, auto_reply, human_reference, annotator_notes):
    """Mock 模式：用关键词规则模拟 LLM 评分，确保可复现。"""
    combined = (annotator_notes + " " + auto_reply).lower()
    reply = auto_reply.lower()

    return {
        "accuracy": _mock_accuracy(combined, reply),
        "helpfulness": _mock_helpfulness(combined, reply),
        "tone": _mock_tone(combined, reply),
        "hallucination": _mock_hallucination(combined, reply),
    }


def _mock_accuracy(combined, reply):
    if any(kw in combined for kw in ["答非所问", "完全错误", "严重错误"]):
        return {"score": 2, "reason": "回复与用户问题匹配度低，存在方向性偏差"}
    if any(kw in combined for kw in ["没有查具体商品", "泛泛讲了", "没有查", "没有查实际"]):
        return {"score": 3, "reason": "回复给出的是通用信息而非针对用户具体情况的答案"}
    if any(kw in combined for kw in ["基本正确", "本身是准确的", "尚可"]):
        return {"score": 4, "reason": "回复信息基本正确，但缺乏个性化确认"}
    if any(kw in combined for kw in ["正确", "准确的", "处理得不错"]):
        return {"score": 4, "reason": "回复信息正确，与人工参考一致"}
    return {"score": 4, "reason": "回复信息整体正确"}


def _mock_helpfulness(combined, reply):
    if any(kw in combined for kw in ["答非所问", "完全无帮助"]):
        return {"score": 1, "reason": "回复与用户诉求脱节，未能提供有效帮助"}
    if any(kw in combined for kw in ["推给了用户", "把责任推给", "让用户自己去"]):
        return {"score": 2, "reason": "回复把问题推回给用户自行解决，未体现主动服务"}
    if any(kw in combined for kw in ["正确但没用", "没有帮用户", "没有主动帮", "没有主动服务"]):
        return {"score": 2, "reason": "回复信息正确但未主动帮助用户，缺乏服务意识"}
    if any(kw in combined for kw in ["没有追问", "没有确认", "没有帮用户实际"]):
        return {"score": 3, "reason": "回复给出方向但未进一步追问关键信息"}
    if any(kw in combined for kw in ["基本合理", "可接受的", "处理得不错"]):
        return {"score": 4, "reason": "回复提供了有效指导"}
    if any(kw in combined for kw in ["会协助", "帮您", "我帮", "请告诉我"]):
        return {"score": 4, "reason": "回复体现了协助意愿或主动追问"}
    if any(kw in reply for kw in ["我帮您", "我来帮", "请提供", "告诉我"]):
        return {"score": 4, "reason": "回复中包含主动协助的表达"}
    return {"score": 3, "reason": "回复给出通用方案但未个性化处理"}


def _mock_tone(combined, reply):
    if any(kw in combined for kw in ["情绪安抚不够", "没有安抚", "安抚不够"]):
        return {"score": 2, "reason": "用户处于焦虑/愤怒状态，回复未充分安抚情绪"}
    if any(kw in combined for kw in ["情绪", "生气", "害怕", "焦虑", "不满"]):
        if any(kw in reply for kw in ["抱歉", "对不起", "理解您", "理解你的", "非常抱歉", "深感抱歉"]):
            return {"score": 4, "reason": "回复识别到了用户情绪并有道歉/共情，但力度可加强"}
        return {"score": 3, "reason": "用户有情绪诉求，回复语气偏中性，缺乏针对性安抚"}
    if any(kw in reply for kw in ["非常抱歉", "深感抱歉", "抱歉给您"]):
        return {"score": 5, "reason": "回复表达了真诚的歉意，语气温暖"}
    if any(kw in reply for kw in ["抱歉", "感谢您", "感谢你的"]):
        return {"score": 4, "reason": "回复有基本礼貌用语，语气得体"}
    return {"score": 4, "reason": "回复语气礼貌且中性"}


def _mock_hallucination(combined, reply):
    if any(kw in combined for kw in ["编造", "虚构", "不存在"]):
        return {"score": 2, "reason": "回复可能包含编造或未经证实的信息"}
    if any(kw in reply for kw in ["会加强", "会反馈", "会尽快"]):
        return {"score": 4, "reason": "回复包含模糊承诺，但整体未编造事实"}
    if any(kw in reply for kw in ["1-3个工作日", "3-7个工作日", "5-15个工作日"]):
        return {"score": 4, "reason": "回复包含具体时效信息，属于标准政策引用，可信度较高"}
    return {"score": 5, "reason": "回复内容均为通用客服话术或标准政策，未编造信息"}
