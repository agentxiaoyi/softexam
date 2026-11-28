# -*- coding: utf-8 -*-
"""诊断卷：分层抽样出卷 → 判分 → 考点掌握度 → 定点补漏。

设计原则
1. 广度优先：一次诊断 = 30 题覆盖 30 个考点（一考点一题），目的是采样定位，不是打分排名
2. 考点优先：优先抽"有明确考点的题"，"综合"（解析没写考查点）只在名额不足时补齐
3. 可复测：同一考点有多道题时，换 seed 就能换题，避免背答案
4. 不泄露答案：试卷对象只返回题干与选项，答案在判分时才取

不依赖 embedding 模型，只读 softexam_corpus.json，启动即可用。
"""
import json
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS_FILE = os.path.join(ROOT, "softexam_corpus.json")

# 手工维护的考点依赖（软考知识点是拓扑序，不是扁平清单）
# 只收录有把握的常识性依赖，宁可留空也不乱连
PREREQ = {
    "PV操作": ["操作系统", "计算机基础"],
    "死锁": ["操作系统", "PV操作"],
    "数据结构": ["计算机基础"],
    "关系模式": ["数据库系统"],
    "数据库系统": ["计算机基础"],
    "需求分析": ["软件工程基础"],
    "结构化分析": ["软件工程基础"],
    "结构化设计": ["结构化分析"],
    "测试用例": ["软件工程基础"],
    "黑盒测试": ["测试用例"],
    "面向对象编程": ["计算机基础"],
    "面向对象": ["面向对象编程"],
    "IP地址": ["计算机网络"],
    "网络管理": ["计算机网络"],
    "网络故障排查": ["计算机网络", "网络管理"],
    "信息安全基础": ["计算机网络"],
    "对称加密": ["信息安全基础"],
    "计算机网络": ["计算机基础"],
}

LEVEL_RULES = [(0.85, "稳", "🟢"), (0.55, "在边缘", "🟡"), (0.0, "空", "🔴")]

_corpus = None


def corpus():
    global _corpus
    if _corpus is None:
        with open(CORPUS_FILE, encoding="utf-8") as f:
            _corpus = json.load(f)
    return _corpus


_NO_IMG = re.compile(r"如下图所示|如下图|下图中|下图所示|见下图|如图.{0,6}所示")


def usable():
    """能出卷的题：选项至少 3 个、有答案、有解析，且不依赖图片、没被复核剔除。

    带图的题（"如下图所示"）在纯文本界面上没法作答，必须挡在卷子外面。
    题干里出现"如下图"就当它带图，因为题库的 has_image 标记本身漏了几题。
    """
    return [q for q in corpus()
            if len(q.get("options", {})) >= 3 and q.get("answer") and q.get("analysis")
            and not q.get("has_image")
            and not q.get("dropped")
            and not _NO_IMG.search(q.get("stem", ""))]


def topics():
    return sorted({q["topic"] for q in usable()})


def build_paper(n=30, chapter=None, seed=None, exclude_ids=None):
    """按考点分层抽样出一份诊断卷。

    返回 {"items": [...], "answers": {uid: 字母}, "meta": {...}}
    answers 单独存，页面只渲染 items。
    """
    rng = random.Random(seed)
    pool = usable()
    if chapter:
        pool = [q for q in pool if q["chapter"] == chapter]
    if exclude_ids:
        pool = [q for q in pool if _uid(q) not in exclude_ids]

    groups = defaultdict(list)
    for q in pool:
        groups[q["topic"]].append(q)

    # 1. 先按考点组大小降序，取大的（代表出题频率高的主干考点）
    named = [(t, v) for t, v in groups.items() if t != "综合"]
    named.sort(key=lambda kv: (-len(kv[1]), kv[0]))

    picked = []
    for t, items in named:
        if len(picked) >= n:
            break
        picked.append(rng.choice(items))

    # 2. 名额没满：用"综合"和其他多题考点补
    if len(picked) < n:
        rest = [q for q in pool if q not in picked]
        rng.shuffle(rest)
        picked.extend(rest[: n - len(picked)])

    rng.shuffle(picked)  # 打乱顺序，避免按考点顺序出题

    items, answers = [], {}
    for i, q in enumerate(picked, 1):
        uid = _uid(q)
        items.append({
            "no": i,
            "uid": uid,
            "qno": q["qno"],
            "chapter": q["chapter"],
            "topic": q["topic"],
            "stem": q["stem"],
            "options": q["options"],
        })
        answers[uid] = list(q["answer"].values())[0]

    return {
        "items": items,
        "answers": answers,
        "meta": {
            "n": len(items),
            "topics_covered": len({it["topic"] for it in items}),
            "chapter": chapter or "全部科目",
            "seed": seed,
        },
    }


def _uid(q):
    return f"{q['chapter']}|{q['qno']}"


def grade(paper, user_answers):
    """判分并按考点聚合。

    user_answers: {uid: "A"}，未作答记为空。
    """
    by_topic = defaultdict(lambda: {"n": 0, "right": 0, "wrong": [], "sku": []})
    right = 0
    for it in paper["items"]:
        uid, tp = it["uid"], it["topic"]
        std = paper["answers"].get(uid, "")
        got = (user_answers or {}).get(uid, "") or ""
        by_topic[tp]["n"] += 1
        if got == std:
            right += 1
            by_topic[tp]["right"] += 1
        else:
            by_topic[tp]["wrong"].append({
                "no": it["no"], "uid": uid, "topic": tp,
                "stem": it["stem"], "options": it["options"],
                "std": std, "got": got,
            })
        by_topic[tp]["sku"].append(it["uid"])

    stats = []
    for tp, g in by_topic.items():
        rate = g["right"] / g["n"] if g["n"] else 0
        label, dot = next((lb, d) for th, lb, d in LEVEL_RULES if rate >= th)
        stats.append({
            "topic": tp,
            "n": g["n"],
            "right": g["right"],
            "wrong_n": g["n"] - g["right"],
            "rate": round(rate, 2),
            "level": label,
            "dot": dot,
            "wrong": g["wrong"],
        })

    stats.sort(key=lambda s: (s["rate"], -s["n"]))
    total = len(paper["items"])
    return {
        "total": total,
        "right": right,
        "score100": round(right / total * 100, 1) if total else 0,
        "pass_est": "稳过" if total and right / total >= 0.6 else
                    ("在边缘" if total and right / total >= 0.45 else "未达标"),
        "by_topic": stats,
        "weak": [s for s in stats if s["rate"] < 0.85],
    }


def dependency_hint(topic, mastery=None):
    """返回该考点的前置依赖与就绪情况"""
    pres = PREREQ.get(topic, [])
    if not pres:
        return {"topic": topic, "prereq": [], "ready": 1.0, "hint": ""}
    mastery = mastery or {}
    known = [p for p in pres if mastery.get(p) == "稳"]
    ready = len(known) / len(pres)
    if ready >= 1:
        hint = "前置已就绪，可以直接补这一块。"
    elif ready > 0:
        hint = f"建议先补：{'、'.join(p for p in pres if p not in known)}"
    else:
        hint = f"前置全空，必须先补：{'、'.join(pres)}"
    return {"topic": topic, "prereq": pres, "ready": round(ready, 2), "hint": hint}


def priority(topic_stat, mastery=None, weight=None):
    """补漏优先级 = 分值权重 × 掌握缺口 × 前置就绪度"""
    gap = 1 - topic_stat["rate"]
    w = weight if weight is not None else 1.0
    dep = dependency_hint(topic_stat["topic"], mastery)
    ready = max(0.25, dep["ready"])   # 前置全空时不完全归零，仍给基础分
    return round(w * gap * ready, 3)


def drill(topic, k=6):
    """取某个考点的题用于补漏（含答案与解析）"""
    items = [q for q in usable() if q["topic"] == topic]
    items.sort(key=lambda q: -len(q.get("analysis", "")))
    return [{
        "chapter": q["chapter"], "qno": q["qno"],
        "stem": q["stem"], "options": q["options"],
        "answer": "".join(f"({k2}){v}" for k2, v in sorted(q["answer"].items(), key=lambda kv: int(kv[0]))),
        "analysis": q["analysis"],
    } for q in items[:k]]


def fmt_heatmap(result):
    """把判分结果渲染成 Markdown 热力图"""
    lines = [
        f"**得分 {result['score100']} / 100**　（{result['right']}/{result['total']} 题）　"
        f"估算：{result['pass_est']}",
        "",
        "> 及格线约 45/75（60%）。这里给的不是排名，是**定位**：哪块空、哪块稳。",
        "",
        "| | 考点 | 题数 | 对 | 掌握 |",
        "|---|---|---|---|---|",
    ]
    for s in result["by_topic"]:
        lines.append(f"| {s['dot']} | {s['topic']} | {s['n']} | {s['right']} | {s['level']} {int(s['rate']*100)}% |")

    weak = [s for s in result["by_topic"] if s["rate"] < 0.85]
    if weak:
        lines += ["", "### 建议补漏顺序", ""]
        mastery = {s["topic"]: s["level"] for s in result["by_topic"]}
        ranked = sorted(weak, key=lambda s: -priority(s, mastery))
        for i, s in enumerate(ranked, 1):
            dep = dependency_hint(s["topic"], mastery)
            lines.append(f"{i}. **{s['topic']}**（对了 {s['right']}/{s['n']}）"
                         + (f" —— {dep['hint']}" if dep["hint"] else ""))
    return "\n".join(lines)


def fmt_wrongdedail(result, limit=12):
    """错题明细"""
    rows = []
    for s in result["by_topic"]:
        for w in s["wrong"]:
            rows.append(w)
    if not rows:
        return "全部答对，没有错题。"
    lines = ["### 错题明细", "", "| 题 | 考点 | 你的答案 | 正确答案 |", "|---|---|---|---|"]
    for w in rows[:limit]:
        lines.append(f"| {w['no']} | {w['topic']} | {w['got'] or '未答'} | {w['std']} |")
    if len(rows) > limit:
        lines.append(f"\n> 共 {len(rows)} 道错题，只列前 {limit} 道。")
    return "\n".join(lines)


def exam_chapters():
    return sorted({q["chapter"] for q in usable()})


SUMMARY_PROMPT = """你是软考辅导老师。下面是同一个考点的若干真题与解析。
请归纳出这个考点的「一句话总结 + 3 条易错点」。

要求：
1. 只能依据给出的题目与解析，不许补充资料里没有的知识
2. 一句话总结要具体到能直接做题的程度，不要写"需要掌握XX"这种空话
3. 易错点要写"容易错在哪、为什么错"
4. 输出格式：

【一句话总结】
……

【易错点】
1. ……
2. ……
3. ……
"""


def summarize_topic(topic, items, api_key=None, base_url=None, model=None):
    """让 LLM 把同一考点的多道题归纳成一句话总结 + 易错点。失败返回空串。"""
    if not items:
        return ""
    import os
    from openai import OpenAI

    key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return ""  # 没配密钥就不做归纳，留空，不阻断补漏页
    client = OpenAI(api_key=key, base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    body = []
    for i, it in enumerate(items, 1):
        opts = " ".join(f"{k}．{v}" for k, v in sorted(it["options"].items()))
        body.append(f"[{i}] {it['stem']}\n{opts}\n答案：{it['answer']}\n解析：{it['analysis'][:400]}")
    try:
        resp = client.chat.completions.create(
            model=model or os.getenv("LLM_MODEL", "deepseek-chat"),
            messages=[
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": f"考点：{topic}\n\n" + "\n\n".join(body)},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[warn] 归纳失败: {e}")
        return ""


def fmt_drill(topic, items, summary=""):
    """补漏页的 Markdown"""
    parts = [f"## 考点：{topic}", f"题库中该考点共 {len(items)} 题。", ""]
    if summary:
        parts += [summary, "", "---", ""]
    for i, it in enumerate(items, 1):
        opts = "\n".join(f"{k}．{v}" for k, v in sorted(it["options"].items()))
        warn = ""
        if it.get("suspect"):
            warn = (f"\n> ⚠️ **这题答案存疑**：{it.get('suspect_reason', '')}。"
                    f"背之前建议对照教材核实，别直接记结论。\n")
        parts.append(f"**{i}. 【{it['chapter']} 第{it['qno']}题】**\n{it['stem']}\n\n{opts}\n\n"
                     f"> 正确答案：{it['answer']}\n>\n> 解析：{it['analysis']}\n{warn}")
    return "\n".join(parts)


if __name__ == "__main__":
    p = build_paper(n=30, seed=42)
    print(f"出卷：{p['meta']}")
    print(f"覆盖考点：{p['meta']['topics_covered']}")
    # 模拟全对
    g = grade(p, p["answers"])
    print("\n全对：", g["score100"], g["pass_est"])
    # 模拟乱答
    import random
    rng = random.Random(1)
    fake = {it["uid"]: rng.choice("ABCD") for it in p["items"]}
    g2 = grade(p, fake)
    print("\n随机答：", g2["score100"], g2["pass_est"])
    print()
    print(fmt_heatmap(g2))
    print()
    print(fmt_wrongdedail(g2, 6))
