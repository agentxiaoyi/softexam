"""
AgentXiaoyi · 魔搭创空间最小验证版
兼容 Gradio 5.x 与 6.x（6.x 的 Chatbot 已移除 type 参数，这里做版本分支）
"""
import os
import gradio as gr
from openai import OpenAI

# ---------- 配置：全部走环境变量 ----------
API_KEY = os.getenv("MODELSCOPE_API_KEY", "")
BASE_URL = os.getenv("MODELSCOPE_BASE_URL", "https://api-inference.modelscope.cn/v1")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-8B")

SYSTEM_PROMPT = """你是「Agent小翊」，一个正在搭建中的 AI 助教。
当前版本尚未接入知识库，请如实说明，不要编造资料。
回答要求：
1. 中文，简洁，先给结论再解释。
2. 不确定的内容明确说“我不确定”，禁止编造数据、文献、法条。
3. 如果用户问知识库相关问题，说明当前是最小验证版本，知识库即将上线。"""

client = OpenAI(base_url=BASE_URL, api_key=API_KEY) if API_KEY else None

try:
    GD_MAJOR = int(gr.__version__.split(".")[0])
except Exception:
    GD_MAJOR = 5


def reply(history):
    """输入完整对话历史，返回更新后的历史"""
    if client is None:
        history = list(history)
        history.append({"role": "assistant",
                        "content": "⚠️ 未配置 MODELSCOPE_API_KEY，请在「部署设置」的密文变量里添加后重新部署。"})
        return history

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history:
        role = m.get("role") if isinstance(m, dict) else "user"
        content = m.get("content") if isinstance(m, dict) else str(m)
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    try:
        resp = client.chat.completions.create(
            model=MODEL_ID, messages=messages, temperature=0.3
        )
        text = resp.choices[0].message.content
    except Exception as e:
        text = (f"⚠️ 调用失败：{type(e).__name__}: {e}\n\n"
                f"请检查：① MODELSCOPE_API_KEY 是否正确；② MODEL_ID 是否为可用模型 ID。")

    history = list(history)
    history.append({"role": "assistant", "content": text})
    return history


def user_submit(message, history):
    if not message:
        return "", history
    history = list(history)
    history.append({"role": "user", "content": message})
    return "", history


with gr.Blocks(title="AgentXiaoyi · 最小验证版") as demo:
    gr.Markdown(
        "# AgentXiaoyi · 最小验证版\n"
        "魔搭创空间部署链路的第一个可运行版本。验证通过后，接入 Retrieve Core 与知识库。"
    )
    # Gradio 6 已移除 Chatbot 的 type 参数；5.x 需显式声明 messages 格式
    if GD_MAJOR >= 6:
        chatbot = gr.Chatbot(height=480, label="对话")
    else:
        chatbot = gr.Chatbot(type="messages", height=480, label="对话")
    msg = gr.Textbox(placeholder="输入你的问题，回车发送…", label="", show_label=False)
    with gr.Row():
        clear = gr.Button("清空对话")
    gr.Markdown(
        "> 当前版本仅接通大模型对话，**未接入知识库**，回答不提供资料溯源。"
    )

    msg.submit(user_submit, [msg, chatbot], [msg, chatbot], queue=False).then(
        reply, chatbot, chatbot
    )
    clear.click(lambda: [], None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
