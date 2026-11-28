# -*- coding: utf-8 -*-
"""软考真题检索问答 —— 多轮对话版。

四个能力：
1. 多轮改写      追问（"这题为什么选C"）先被 LLM 改写成独立问题，再做检索
2. 系统关键词    从问题里抽出软考术语（考点标签 + 词表命中），既用于检索闸门，也回显给用户
3. 混合检索      全库余弦 + 考点标签命中 + 术语字面命中，三路融合
4. 出处校验      答案里引用的每道题都必须真的在召回列表里

与小说版的区别：切块单位是"一道题"，所以命中任一块就把整道题（题干+解析）一起取回，
上下文永远是完整的一题，不会出现"只给了答案不给解析"。
"""
import json
import os
import re
import pickle

import faiss
import numpy as np
import torch
from openai import OpenAI
from sentence_transformers import SentenceTransformer

import jieba
import jieba.posseg as pseg

jieba.setLogLevel(20)

ROOT = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(ROOT, "softexam.index")
CHUNK_FILE = os.path.join(ROOT, "softexam_chunks.pkl")
DICT_FILE = os.path.join(ROOT, "softexam_dict.txt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 魔搭模型库上的 bge-small-zh-v1.5 镜像；本地有权重目录时优先用本地
MS_MODEL_ID = os.getenv("MS_MODEL_ID", "Xorbits/bge-small-zh-v1.5")


def _resolve_model_path():
    """本地权重目录存在就用本地；否则从 ModelScope 拉到跨平台可写的缓存目录。"""
    local = os.path.join(ROOT, "bge-small-zh-v1.5")
    if os.path.isdir(local) and os.path.exists(os.path.join(local, "config.json")):
        return local
    # 环境变量优先；缺省落到当前用户目录下的缓存（Windows/macOS/Linux 均可写），
    # 不再写死魔搭容器的 /mnt/workspace/models。
    cache = os.environ.get("MODEL_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "softexam", "models"
    )
    os.makedirs(cache, exist_ok=True)
    from modelscope import snapshot_download
    return snapshot_download(MS_MODEL_ID, cache_dir=cache)

RECALL_PER_QUERY = 6     # 每个查询召回几块
MAX_CTX_CHARS = 5200     # 上下文预算
MAX_QUESTIONS = 6        # 最多取几道题进上下文
MIN_SIM = 0.28
TOPIC_BONUS = 0.30       # 考点标签直接命中
TERM_BONUS = 0.12        # 术语字面命中
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# ---------- 领域词表 ----------
TERMS = []
if os.path.exists(DICT_FILE):
    with open(DICT_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                w = parts[0]
                TERMS.append(w)
                jieba.add_word(w, freq=800)

TERMS_SORTED = sorted(set(TERMS), key=len, reverse=True)

# ---------- LLM ----------
# 密钥只从环境变量读，不写进仓库；魔搭在「环境变量-密文变量」里配 DEEPSEEK_API_KEY
API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
# 新版 openai SDK 在 api_key 为空时构造即抛 Missing credentials；无密钥时置 None，调用点判空降级
client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if API_KEY else None

REWRITE_PROMPT = """你是软考助教的对话理解器。用户在连续提问，需要把当前这句追问改写成
一个可以独立检索的问题（补全指代的对象）。

规则：
1. 只输出改写后的问题本身，一行，不要解释、不要引号、不要前缀
2. 如果当前问题本身已经完整独立，原样输出
3. 改写时保留用户提到的题号、选项字母、术语，不要替换成别的词
4. 不要凭空添加用户没说过的知识点"""

PLAN_PROMPT = """你是软考检索规划器。用户要在软考历年真题库里找答案。
请把问题拆成 2-3 个互补的检索查询。

约束：
1. 只能使用用户问题里出现过的术语，禁止自行添加知识点名称
2. 用户提到具体题号（如"第12题"）时，查询里保留该题号
3. 用户问的是概念（如"什么是海明码"），查询就用该概念名
4. 每个查询简短，不要带"请问""帮我"等客套

只输出 JSON：{"queries": ["查询1", "查询2"]}"""

ANSWER_PROMPT = """你是软考真题助教，面向参加计算机技术与软件专业技术资格（水平）考试的考生。

铁律：
- 只能依据下面【参考资料】里的题目与解析作答，**不许使用你自己的记忆补全**。
- 资料里没有的，直接说"题库中未检索到相关内容"。
- 不许伪造题号。引用时必须用参考资料里【…】那行原样照抄。

回答要求：
1. 先给结论，再给依据
2. 如果是选择题，明确说出正确答案是哪一项，然后解释为什么
3. 区分"这一题的答案"和"这个知识点的通用规则"，不要把单题结论泛化成普适规律
4. 每个结论后标出处，格式：【出处：2018年软件设计师 第10题 · 流水线】
   方括号里的内容照抄参考资料那行【…】的内部文字，**不要把【】套在里面写两遍**
5. 资料只覆盖问题一部分时，说明"题库中仅找到…，其余未检索到"
6. 如果用户问到具体题号但题库里没有该题，如实说明并给出最接近的相关题目

参考资料：
{context}

考生的问题：{question}
"""

# ---------- 加载 ----------
print("[softexam] 加载模型与索引 ...")
model = SentenceTransformer(_resolve_model_path(), device=DEVICE)
index = faiss.read_index(INDEX_FILE)
with open(CHUNK_FILE, "rb") as f:
    chunks = pickle.load(f)

N = len(chunks)
VECTORS = index.reconstruct_n(0, N)
TOPICS = sorted({c["topic"] for c in chunks if c.get("topic")})
QTEXT = [c["text"] for c in chunks]          # 用于字面扫描
print(f"[softexam] 块数 {N} | 题目 {len({(c['chapter'], c['qno']) for c in chunks})} | "
      f"考点 {len(TOPICS)} | 术语 {len(TERMS_SORTED)}")


def encode_query(q):
    return model.encode([QUERY_INSTRUCTION + q], normalize_embeddings=True)[0]


# ---------- 多轮 ----------
PRONOUN_RE = re.compile(r"(这题|这道|这个题|它|该题|上一题|这|那|上面|刚才|为什么选|怎么选|不对)")


def needs_rewrite(question, history):
    if not history:
        return False
    return len(question) <= 22 or bool(PRONOUN_RE.search(question))


def recent_dialog(history, turns=2):
    """从 Gradio messages 里取最近几轮，转成纯文本"""
    msgs = [m for m in history if isinstance(m, dict) and m.get("content")]
    msgs = msgs[-(turns * 2):]
    lines = []
    for m in msgs:
        role = "用户" if m.get("role") == "user" else "助教"
        content = str(m["content"]).replace("\n", " ")[:300]
        lines.append(f"{role}：{content}")
    return "\n".join(lines)


def contextualize(question, history):
    """把追问改写成独立问题；失败则退回原问题"""
    if not needs_rewrite(question, history):
        return question
    if client is None:
        return question
    dialog = recent_dialog(history)
    if not dialog:
        return question
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"对话历史：\n{dialog}\n\n当前追问：{question}\n\n改写："},
            ],
            temperature=0,
        )
        out = resp.choices[0].message.content.strip().strip('"').strip("“”")
        out = out.split("\n")[0].strip()
        if 4 <= len(out) <= 120:
            return out
    except Exception as e:
        print(f"[warn] 改写失败: {e}")
    return question


# ---------- 系统关键词 ----------
STOP_TERM = {"什么", "哪些", "怎么", "为什么", "如何", "多少", "几个", "哪个", "是否", "可以"}


# 单字术语：软考里"栈/图/树"是高频核心词，但单字直接匹配容易误中，限定白名单
SINGLE_TERMS = {"栈", "图", "树", "锁", "码"}


def extract_keywords(text):
    """返回 (命中的领域术语, 命中的考点标签)"""
    # 1. 领域词表最长匹配
    hits = []
    rest = text
    for t in TERMS_SORTED:
        ok_len = len(t) >= 2 or t in SINGLE_TERMS
        if t in rest and ok_len:
            hits.append(t)
            rest = rest.replace(t, " ")
    # 2. 题号 / 选项字母
    for m in re.finditer(r"第\s*(\d+)\s*题", text):
        hits.append(f"第{m.group(1)}题")
    # 3. 考点标签模糊命中（考点名出现在问题里）
    topic_hits = [tp for tp in TOPICS if tp and len(tp) >= 3 and tp in text]
    return list(dict.fromkeys(hits)), topic_hits


def extract_entities(text):
    """分词后取实词短语，做字面兜底（处理词表里没收录的专名）"""
    q = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", text)
    toks = [(w, f) for w, f in pseg.cut(q) if w.strip()]
    VIRTUAL = set("的了着过是在和与就都而把被给对从向为以及吗呢吧啊很更最也还又只但却将个")
    cands = []
    n = len(toks)
    for i, (w, f) in enumerate(toks):
        if len(w) < 2 or w in STOP_TERM or any(ch in VIRTUAL for ch in w):
            continue
        cands.append(w)
        combo = w
        for j in range(i + 1, min(i + 3, n)):
            nw, _ = toks[j]
            if any(ch in VIRTUAL for ch in nw):
                break
            combo += nw
            if len(combo) <= 8:
                cands.append(combo)
    return list(dict.fromkeys(cands))


# ---------- 检索 ----------
def plan_queries(question):
    if client is None:
        return []
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": PLAN_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        return [str(x).strip() for x in data.get("queries", []) if str(x).strip()][:3]
    except Exception as e:
        print(f"[warn] 检索规划失败: {e}")
        return []


def multi_retrieve(question):
    """三路融合：向量 / 考点标签 / 术语字面"""
    queries = [question] + plan_queries(question)

    pool, base_sims = {}, None
    for k, q in enumerate(queries):
        sims = VECTORS @ encode_query(q)
        if k == 0:
            base_sims = sims
        for i in np.argsort(-sims)[:RECALL_PER_QUERY]:
            s = float(sims[i])
            if s >= MIN_SIM:
                pool[int(i)] = max(pool.get(int(i), 0.0), s)

    keywords, topic_hits = extract_keywords(question)
    bonus = {}

    # 考点标签命中：题目考点名包含某个命中考点
    for i, c in enumerate(chunks):
        for tp in topic_hits:
            if tp and tp in c.get("topic", ""):
                bonus[i] = bonus.get(i, 0.0) + TOPIC_BONUS
                break

    # 术语/实体字面命中
    ents = extract_entities(question)
    for i, t in enumerate(QTEXT):
        for e in ents:
            if len(e) >= 2 and e in t:
                bonus[i] = bonus.get(i, 0.0) + TERM_BONUS
                break

    final = dict(pool)
    for i, b in bonus.items():
        base = float(base_sims[i]) if base_sims is not None else 0.0
        final[i] = max(final.get(i, 0.0), base) + b

    hits = sorted(((s, i) for i, s in final.items()), key=lambda x: -x[0])
    return hits, queries, keywords, topic_hits


# ---------- 上下文：按题聚合 ----------
def question_key(c):
    return (c["chapter"], c["qno"])


def build_context(hits):
    """把命中的块按"题"聚合，题干+解析一起给，避免只给答案不给依据"""
    by_q = {}
    for rank, (sim, idx) in enumerate(hits):
        c = chunks[idx]
        key = question_key(c)
        if key not in by_q and len(by_q) >= MAX_QUESTIONS:
            continue
        g = by_q.setdefault(key, {"sim": 0.0, "chunk_ids": set()})
        g["sim"] = max(g["sim"], sim)
        g["chunk_ids"].add(idx)

    # 每道被选中的题，补齐它的全部块（题干块 + 解析块）
    ordered = sorted(by_q.items(), key=lambda kv: -kv[1]["sim"])
    blocks, used, total = [], [], 0
    for key, g in ordered:
        sibs = [i for i, c in enumerate(chunks) if question_key(c) == key]
        merged = sorted(set(sibs) | g["chunk_ids"], key=lambda i: chunks[i]["part"])
        body_parts, sim = [], g["sim"]
        for i in merged:
            c = chunks[i]
            # 去掉块头那行【…】，聚合后统一写一次
            txt = c["text"]
            if txt.startswith("【"):
                txt = txt.split("\n", 1)[1] if "\n" in txt else txt
            body_parts.append(txt)
        body = "\n".join(body_parts)
        c0 = chunks[merged[0]]
        title = f"【{c0['chapter']} 第{c0['qno']}题 · {c0['topic']}】"
        if total + len(body) > MAX_CTX_CHARS and blocks:
            break
        total += len(body)
        blocks.append(f"{title}\n{body}")
        used.append({
            "title": title,
            "chapter": c0["chapter"],
            "qno": c0["qno"],
            "topic": c0["topic"],
            "sim": sim,
            "text": body,
            "answer": c0.get("answer", {}),
            "options": c0.get("options", {}),
        })
    return "\n\n".join(blocks), used


# ---------- 出处校验 ----------
CITE_RE = re.compile(r"【出处[：:]([^】]+)】")


def verify_citations(answer, used):
    cited = [c.strip() for c in CITE_RE.findall(answer)]
    if not cited:
        return []
    real = [u["title"].strip("【】") for u in used]
    bad = []
    for c in cited:
        if not any(c in r or r in c for r in real):
            bad.append(c)
    return sorted(set(bad))


# ---------- 主入口 ----------
def ask(question, history=None):
    """返回 (答案, 用到的题目, 检索查询, 系统关键词, 出处校验失败)"""
    history = history or []
    standalone = contextualize(question, history)

    hits, queries, keywords, topic_hits = multi_retrieve(standalone)
    all_kw = list(dict.fromkeys(keywords + topic_hits))

    if not hits:
        return ("题库中未检索到相关内容。当前题库覆盖 2018 年上半年软考的信息处理技术员、"
                "网络管理员两科真题，若问题超出范围请换个说法。",
                [], queries, all_kw, [])

    context, used = build_context(hits)
    if not context:
        return "题库中未检索到相关内容。", [], queries, all_kw, []

    if client is None:
        ans = ("⚠️ 未配置 DeepSeek API Key，未做 AI 归纳与解答，以下为检索到的题库原文：\n\n" + context)
        return ans, used, queries, all_kw, []

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": ANSWER_PROMPT.format(
            context=context, question=standalone)}],
        temperature=0.2,
    )
    ans = resp.choices[0].message.content
    bad = verify_citations(ans, used)
    return ans, used, queries, all_kw, bad


if __name__ == "__main__":
    hist = []
    while True:
        q = input("\n问题（回车退出）：").strip()
        if not q:
            break
        ans, used, queries, kw, bad = ask(q, hist)
        print("\n=== 改写后 ===")
        print(queries[0])
        print("\n=== 系统关键词 ===", kw)
        print("\n=== 检索查询 ===")
        for i, x in enumerate(queries, 1):
            print(f"  {i}. {x}")
        print("\n=== 回答 ===\n", ans)
        if bad:
            print("\n⚠️ 出处校验失败：", bad)
        print("\n=== 命中题目 ===")
        for u in used:
            print(f"  [{u['sim']:.3f}] {u['title']}  答案={u['answer']}")
        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
