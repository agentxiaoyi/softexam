# softexam —— 软考真题诊断与补漏助教

不是题库，是**反馈回路**。核心回答三个问题：离及格差多少 → 差在哪几块 → 先补哪个。

## 快速开始

### 1. 克隆并安装依赖

```bash
git clone <仓库地址>
cd softexam

# 本地自行安装（含 torch）
pip install -r requirements-local.txt

# 已预装 torch 的部署镜像（如魔搭）：改用
pip install -r requirements.txt
```

### 2. 配置 LLM 密钥（可选）

自由提问和考点归纳需要 DeepSeek 密钥；**不配也能出卷、检索题库原文**（走降级）。

```bash
# Linux / macOS
export DEEPSEEK_API_KEY=你的key

# Windows PowerShell
$env:DEEPSEEK_API_KEY="你的key"
```

可选环境变量：

| 变量 | 说明 | 默认 |
|---|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek 密钥 | 空（降级模式） |
| `LLM_BASE_URL` | LLM 接口地址 | `https://api.deepseek.com/v1` |
| `LLM_MODEL` | 模型名 | `deepseek-chat` |
| `MODEL_CACHE_DIR` | 向量模型缓存目录 | `~/.cache/softexam/models` |
| `GRADIO_SERVER_NAME` | 监听地址 | `127.0.0.1`（容器部署设 `0.0.0.0`） |
| `GRADIO_SERVER_PORT` | 端口 | `7860` |

### 3. 启动

```bash
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

首次启动会下载 `bge-small-zh-v1.5` 向量模型到缓存目录（约 180MB），之后可离线运行。启动约需 1 分钟（加载模型 + 向量索引）。

## 三个页签

**① 诊断卷**
按考点分层抽 30 题（每题来自不同考点，尽量打散），15 分钟做完交卷。
判分后给：
- 得分与及格估算（45/75 = 60% 为及格线）
- 考点热力图：🟢 ≥85% / 🟡 ≥55% / 🔴 <55%
- 一排「点我补漏」按钮，点了直接跳到该考点页面
- 补漏顺序按 `优先级 = 分值权重 × 掌握缺口 × 前置就绪度` 排序（就绪度下限 0.25，不归零）

**② 考点补漏**
某考点全部真题 + 原文解析 + LLM 归纳（一句话总结 + 3 条易错点）。
归纳强制只依据给出的题目，不允许模型自己发挥。

**③ 自由提问**
多轮对话，支持「那它的缺点呢」这类追问（自动改写成独立问题再检索）。
三路混合检索：全库余弦 + 考点标签命中 + 术语字面命中，命中后按题聚合（题干块 + 解析块一起取回）。
题库没有的会说「未检索到」，不靠模型记忆编公式。

## 题库现状

| 项 | 数 |
|---|---|
| 题目 | 224 |
| 切块 | 443 |
| 考点 | 75 |
| 可出卷（选项≥3 + 有答案 + 有解析 + 无图 + 未剔除） | 206 |
| 可出卷考点 | 71 |

科目：2018 上半年 信息处理技术员 / 网络管理员、2018 软件设计师、2024 软件设计师。

## 题库质量治理（重要）

题目从 PDF 抽取，抽错位会让**答案和解析一起错**。错答案比缺功能更致命，所以有一层复核：

`softexam_audit.py`
让模型在**看不到参考答案**的情况下独立做一遍，与题库标定答案比对。
结果存 `softexam_audit.json`。

`softexam_review.py`
把复核结果落成两类处置，跑完 corpus / chunks / index 三者一致：

- **剔除**（`dropped`）：题干与答案自相矛盾、选项文本已损坏（cid 乱码）、依赖截图
- **存疑**（`suspect`）：答案与独立复核冲突但题目本身完整 → 保留，补漏页会显示「这题答案存疑」警示

已剔除 3 题：网络管理员第 42 题（`<br>` 标成「横线」）、网络管理员第 66 题（缺截图）、软件设计师第 25 题（选项乱码 + 双问答案错位）。
已标存疑 7 题：关系代数表格挤成一团、端口隔离层次、故障排查方法、物理模型归属、Redis/MySQL 选择、协议三要素、质量属性定义。

注意：复核比对出来的冲突里有相当一部分是**模型自己算对却填错选项**（例如算出 24 却选 A），
所以 `softexam_audit.json` 里的冲突必须人工过一遍，不能直接当错题处理。

## 文件

运行时（启动 `app.py` 所需）：

```
app.py                Gradio 界面（三页签）
softexam_exam.py      出卷 / 判分 / 热力图 / 依赖排序 / 补漏 / LLM 归纳
softexam_ask.py       检索问答（多轮改写 + 关键词 + 三路融合 + 出处校验）
softexam_corpus.json  224 题结构化数据
softexam_chunks.pkl   443 块
softexam.index        FAISS IndexFlatL2, 512 维
softexam_dict.txt     231 条软考术语（jieba + 关键词抽取）
requirements.txt      部署镜像依赖（不含 torch）
requirements-local.txt 本地开发依赖（含 torch）
```

离线/治理脚本（不参与运行时，重建题库时才用）：

```
softexam_build.py     从 raw txt 解析题目 → 切块 → 编码 → 建 FAISS 索引
softexam_fetch.py     下载原始 PDF 并提取文本
softexam_audit.py     答案独立复核（LLM 盲做一遍）
softexam_review.py    复核结果落地（剔除 / 存疑标记）+ 重建索引
softexam_clean_cid.py 清洗 PDF 抽取残留的 cid / 页眉页脚乱码
softexam_rebuild_index.py 从清洗后 corpus 重建切块与索引
raw/                  原始 PDF 与提取文本（不入库，见 .gitignore）
```

## 已知限制

1. **只有上午选择题**。下午案例分析、论文题一道都没有。
2. 两份清华社 PDF（软件设计师 2018-2022、2016-2020）是纯图片扫描版，`pdfplumber` 与 `pymupdf` 提取均为 0 字符，未接 OCR 就没进库。
3. 37 题考点归为「综合」，靠领域词表兜底，不够精确。
4. `PREREQ` 依赖表只有 17 条手工条目，71 个考点里多数没有前置定义。
5. 限流 `MAX_REQ_PER_MIN=8` 存在 per-session 的 `gr.State` 里，**公网暴露时刷新页面即可绕过**，要给别人用得先改成全局限流 + 加访问密码。
6. 会话状态全在内存，进程重启即丢。
