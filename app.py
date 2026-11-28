# -*- coding: utf-8 -*-
"""软考真题助教 —— Gradio 界面。

三个页签
    ① 诊断卷    按考点分层抽 30 题广度卷 → 判分 → 考点热力图 → 点红块跳补漏
    ② 考点补漏  某考点真题 + 解析 + LLM 一句话归纳
    ③ 自由提问  多轮对话式检索问答

Gradio 6 的两个坑（已踩过）
1. css 必须传给 demo.launch()，写在 gr.Blocks(css=...) 里会被静默忽略
2. Chatbot 内部自适应高度，必须组件参数 height + CSS 上下限一起锁
"""
import functools
import json
import os
import time
from pathlib import Path

import gradio as gr

import softexam_exam as exam
from softexam_ask import ask

MAX_REQ_PER_MIN = 8
MAX_Q = 30
MAX_WEAK_BTN = 30

try:
    _STATS = json.loads((Path(__file__).parent / "softexam_stats.json")
                        .read_text(encoding="utf-8"))
except Exception:
    _STATS = {"questions": 0, "chunks": 0, "topics": 0}

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; padding: 0 16px !important; }
#chatbot { height: 560px !important; min-height: 560px !important; max-height: 560px !important; }
#chatbot .bubble-wrap, #chatbot > div { overflow-y: auto !important; }
#kwbox textarea { height: 92px !important; min-height: 92px !important; max-height: 92px !important; resize: none !important; }
#qbox textarea { height: 108px !important; min-height: 108px !important; max-height: 108px !important; resize: none !important; }
#kwbox textarea, #qbox textarea, #refs textarea { font-size: 13px !important; line-height: 1.6 !important; font-family: inherit !important; }
#refs textarea { height: 330px !important; min-height: 330px !important; max-height: 330px !important; overflow-y: auto !important; resize: none !important; }
#paperbox { max-height: 640px !important; overflow-y: auto !important; padding-right: 8px !important; }
#paperbox > * { flex-shrink: 0 !important; }  /* 不加这行，30 个题框会被均分压成 20px 高，文字全裁掉 */
#weakbtns button { font-size: 12px !important; min-width: 0 !important; padding: 6px 8px !important; }
"""


# ==================== ① 诊断卷 ====================
def gen_paper(chapter_dd):
    chapter = None if not chapter_dd or chapter_dd == "全部科目" else chapter_dd
    paper = exam.build_paper(n=MAX_Q, chapter=chapter)
    items = paper["items"]
    updates = [paper]
    for i in range(MAX_Q):
        if i < len(items):
            it = items[i]
            md = (f"**{it['no']}. 【{it['chapter']} 第{it['qno']}题】{it['stem']}**\n\n"
                  + "\n".join(f"{k}．{v}" for k, v in sorted(it["options"].items())))
            # Gradio 6：Markdown 直接收字符串，Radio 直接收 None；
            # 只有 visible 这种非值属性才需要 gr.update()。传 gr.update(value=...) 会渲染成空白。
            updates += [gr.update(visible=True), md, None]
        else:
            updates += [gr.update(visible=False), "", None]
    tip = (f"已出卷：**{len(items)} 题**，覆盖 **{paper['meta']['topics_covered']} 个考点**"
           f"（{paper['meta']['chapter']}）。做完点「交卷判分」。")
    return [tip] + updates


def submit_paper(paper, *answers):
    """判卷 → 热力图 + 错题 + 一排可点的薄弱考点按钮。

    返回 5 + MAX_WEAK_BTN 个值：热力图 / 错题 / 薄弱考点State / 补漏下拉 / 提示语 / 30 个按钮
    """
    if not paper or not paper.get("items"):
        return (["请先点「生成诊断卷」。", "", [], gr.update(), ""]
                + [gr.update(visible=False, value="")] * MAX_WEAK_BTN)

    ua = {}
    for i, a in enumerate(answers):
        if i < len(paper["items"]) and a:
            ua[paper["items"][i]["uid"]] = a

    res = exam.grade(paper, ua)

    # res["weak"] 是 by_topic 的条目（dict），这里提成考点名，
    # 顺序沿用热力图里那套 priority = 分值权重 × 掌握缺口 × 前置就绪度
    mastery = {s["topic"]: s["level"] for s in res["by_topic"]}
    ranked = sorted(res["weak"], key=lambda s: -exam.priority(s, mastery))
    weak = [s["topic"] for s in ranked]

    if weak:
        hint = (f"**点下面任意一块，直接跳去补那个考点**（共 {len(weak)} 个待补，"
                f"排序依据 = 分值权重 × 掌握缺口 × 前置就绪度）：")
    else:
        hint = "**这次全部答对，没有薄弱考点。** 可以换个科目再测，或者去自由提问里深挖。"

    btn_updates = []
    for i in range(MAX_WEAK_BTN):
        if i < len(weak):
            btn_updates.append(gr.Button(value=f"{i + 1}. {weak[i]}", visible=True))
        else:
            btn_updates.append(gr.Button(visible=False, value=""))

    dd_up = gr.Dropdown(choices=weak, value=(weak[0] if weak else None))
    return [exam.fmt_heatmap(res), exam.fmt_wrongdedail(res), weak, dd_up, hint] + btn_updates


def jump_to_drill(idx, weak_list):
    """点第 idx 个红块 → 切到补漏页，并直接载入该考点。"""
    if not weak_list or idx >= len(weak_list):
        return ("", "这个考点没定位到，先在左边手动选。",
                gr.update(), gr.Tabs(selected="drill_tab"))
    topic = weak_list[idx]
    if isinstance(topic, dict):
        topic = topic.get("topic", "")
    items = exam.drill(topic, k=6)
    summary = exam.summarize_topic(topic, items)
    return (exam.fmt_drill(topic, items, summary),
            f"已从诊断卷跳到「{topic}」，载入 {len(items)} 道题。",
            gr.Dropdown(choices=weak_list, value=topic),
            gr.Tabs(selected="drill_tab"))


# ==================== ② 考点补漏 ====================
def do_drill(topic):
    if not topic:
        return "先在左边选一个考点。", ""
    items = exam.drill(topic, k=6)
    summary = exam.summarize_topic(topic, items)
    return exam.fmt_drill(topic, items, summary), f"已载入「{topic}」{len(items)} 道题。"


# ==================== ③ 自由提问 ====================
def fmt_refs(used):
    if not used:
        return "（本次没有命中任何题目）"
    lines = []
    for u in used:
        ans_vals = u.get("answer", {})
        ans_txt = " / ".join(f"({k}){v}" for k, v in sorted(ans_vals.items())) or "—"
        lines.append(f"· [{u['sim']:.3f}] {u['title'].strip('【】')}")
        lines.append(f"   正确答案：{ans_txt}")
        for k, v in sorted(u.get("options", {}).items()):
            lines.append(f"   {k}．{str(v)[:42]}")
        lines.append("")
    return "\n".join(lines).strip()


def respond(question, history, rate):
    history = history or []
    rate = [t for t in (rate or []) if time.time() - t < 60]

    if not question or not question.strip():
        return "", history, "", "", "", rate

    if len(rate) >= MAX_REQ_PER_MIN:
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"⚠️ 请求太频繁，每分钟最多 {MAX_REQ_PER_MIN} 次。"},
        ]
        return "", history, "", "", "", rate

    rate.append(time.time())
    try:
        ans, used, queries, kw, bad = ask(question, history)
        if bad:
            ans += ("\n\n⚠️ **出处校验提示**：以下出处未能对应到本次命中的题目 —— "
                    + " / ".join(bad))
    except Exception as e:
        ans = (f"⚠️ 出错了：{type(e).__name__}\n{str(e)[:200]}\n\n"
               "常见原因：API key 未配置 / 余额不足 / 网络超时。")
        used, queries, kw = [], [], []

    kw_txt = "、".join(kw) if kw else "（未识别到软考术语）"
    q_txt = "\n".join(f"· {q}" for q in queries)
    history = history + [
        {"role": "user", "content": question.strip()},
        {"role": "assistant", "content": ans},
    ]
    return "", history, kw_txt, q_txt, fmt_refs(used), rate


# ==================== 页面 ====================
with gr.Blocks(title="软考真题助教") as demo:
    gr.Markdown(
        f"""# 软考真题助教
基于 **{_STATS.get('questions', 0)} 道历年真题**（信息处理技术员 / 网络管理员 / 软件设计师）的诊断与补漏工具。
答案只取自题库原文并标注题号出处；题库没覆盖的会说"未检索到"，不靠模型记忆编。
"""
    )

    with gr.Tabs() as tabs:

        # ---------- ① 诊断卷 ----------
        with gr.Tab("① 诊断卷", id="diag_tab"):
            gr.Markdown("一次 30 题覆盖 30 个考点，目的是**定位**你在哪，不是打分排名。")
            with gr.Row():
                chapter_dd = gr.Dropdown(
                    choices=["全部科目"] + exam.exam_chapters(),
                    value="全部科目", label="科目范围", scale=3,
                )
                gen_btn = gr.Button("生成诊断卷", variant="primary", scale=2)
                sub_btn = gr.Button("交卷判分", variant="secondary", scale=2)

            paper_tip = gr.Markdown("还没出卷。点上面的「生成诊断卷」。")
            paper_state = gr.State({})

            q_groups, q_radios = [], []
            with gr.Column(elem_id="paperbox"):
                for i in range(MAX_Q):
                    with gr.Group(visible=False) as g:
                        qm = gr.Markdown("")
                        qr = gr.Radio(choices=["A", "B", "C", "D"], show_label=False,
                                      container=False, interactive=True)
                    q_groups.append((g, qm, qr))
                    q_radios.append(qr)

            with gr.Row():
                heat_md = gr.Markdown("")
                wrong_md = gr.Markdown("")

            # 判卷后浮现的红块按钮：点哪个就直接去补哪个考点
            weak_state = gr.State([])
            weak_hint = gr.Markdown("")
            weak_btns = []
            with gr.Column(elem_id="weakbtns"):
                for r in range(6):
                    with gr.Row():
                        for c in range(5):
                            weak_btns.append(gr.Button("", visible=False, size="sm", scale=1))

        # ---------- ② 考点补漏 ----------
        with gr.Tab("② 考点补漏", id="drill_tab"):
            gr.Markdown("从诊断卷点红块会自动跳到这里；也可以手动选考点。"
                        "内容是**该考点全部真题 + 原文解析 + 一句话归纳**。")
            with gr.Row():
                drill_dd = gr.Dropdown(
                    choices=exam.topics(),
                    value=exam.topics()[0] if exam.topics() else None,
                    label="考点", scale=3,
                )
                drill_btn = gr.Button("载入该考点", variant="primary", scale=2)
            drill_tip = gr.Textbox(label="", show_label=False, interactive=False, value="")
            drill_md = gr.Markdown("")

        # ---------- ③ 自由提问 ----------
        with gr.Tab("③ 自由提问", id="ask_tab"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(elem_id="chatbot", label="对话（支持多轮追问）", height=560)
                    with gr.Row():
                        inp = gr.Textbox(placeholder="例：流水线为什么能提高吞吐率？",
                                         show_label=False, scale=8)
                        btn = gr.Button("提问", variant="primary", scale=1)
                        clear = gr.Button("清空", scale=1)
                    gr.Examples(
                        examples=[
                            "流水线方式为什么能提高系统吞吐率",
                            "数据流图是哪个阶段用的工具",
                            "PV操作里的信号量初值怎么定",
                            "栈和队列的区别是什么",
                            "ping 命令的作用是什么",
                        ],
                        inputs=inp,
                        label="示例问题",
                    )
                with gr.Column(scale=2):
                    kwbox = gr.Textbox(elem_id="kwbox", label="系统关键词", interactive=False, value="")
                    qbox = gr.Textbox(elem_id="qbox", label="本次使用的检索查询", lines=4,
                                      interactive=False, value="")
                    refs_box = gr.Textbox(elem_id="refs", label="命中题目", lines=10,
                                          interactive=False, value="")

            rate_state = gr.State([])

    # ---------- 事件绑定（所有组件定义完之后统一绑定） ----------
    gen_btn.click(
        gen_paper, [chapter_dd],
        [paper_tip, paper_state] + [c for trio in q_groups for c in trio],
    )
    sub_btn.click(
        submit_paper, [paper_state] + q_radios,
        [heat_md, wrong_md, weak_state, drill_dd, weak_hint] + weak_btns,
    )
    drill_btn.click(do_drill, [drill_dd], [drill_md, drill_tip])

    for i, b in enumerate(weak_btns):
        b.click(
            functools.partial(jump_to_drill, i), [weak_state],
            [drill_md, drill_tip, drill_dd, tabs],
        )

    ask_btn_outputs = [inp, chatbot, kwbox, qbox, refs_box, rate_state]
    btn.click(respond, [inp, chatbot, rate_state], ask_btn_outputs)
    inp.submit(respond, [inp, chatbot, rate_state], ask_btn_outputs)
    clear.click(lambda: ("", [], "", "", "", []), None, ask_btn_outputs)


if __name__ == "__main__":
    # 本地默认只绑回环地址；部署到容器/公网时设环境变量
    # GRADIO_SERVER_NAME=0.0.0.0 对外暴露，GRADIO_SERVER_PORT 改端口。
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue(default_concurrency_limit=4, max_size=24).launch(
        server_name=server_name, server_port=server_port, css=CSS
    )
