"""
魔搭创空间最小可跑版 —— 先验证部署链路，再往里接 Retrieve Core
"""
import os
import gradio as gr
from openai import OpenAI

# ---------- 配置（全部走环境变量，绝不硬编码） ----------
API_KEY = os.getenv("MODELSCOPE_API_KEY", "")
BASE_URL = "https://api-inference.modelscope.cn/v1"
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-8B")

SYSTEM_PROMPT = """你是「Agent小翊」，一个正在搭建中的 AI 助教。
当前版本尚未接入知识库，请如实说明这一点，不要编造资料。
回答要求：
1. 中文，简洁，先给结论再解释。
2. 不确定的内容明确说“我不确定”，禁止编造数据、文献、法条。
3. 如果用户问知识库相关问题，说明当前是最小验证版本，知识库即将上线。"""

client = OpenAI(base_url=BASE_URL, api_key=API_KEY) if API_KEY else None


def chat(message, history):
    if client is None:
        yield "⚠️ 未配置 MODELSCOPE_API_KEY，请在创空间设置的环境变量中添加后重新上线。"
        return

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history:
        role = m.get("role") if isinstance(m, dict) else "user"
        content = m.get("content") if isinstance(m, dict) else str(m)
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": message})

    try:
        stream = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            stream=True,
            temperature=0.3,
        )
        partial = ""
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                partial += delta.content
                yield partial
    except Exception as e:
        yield f"⚠️ 调用失败：{type(e).__name__}: {e}\n\n请检查：① MODELSCOPE_API_KEY 是否正确；② MODEL_ID 是否为可用模型 ID。"


demo = gr.ChatInterface(
    fn=chat,
    type="messages",
    title="AgentXiaoyi · 最小验证版",
    description="魔搭创空间部署链路的第一个可运行版本。部署验证通过后，接入 Retrieve Core 与知识库。",
    examples=["你好，介绍一下你自己", "这个版本能查知识库吗？"],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
