# FastAPI 聊天机器人服务（郭德纲风格）+ 多会话管理
# 启动：d:/project/uv_project/20261125_uv/.venv/Scripts/python.exe 20261127/chatbot_server.py
# 浏览器打开：http://127.0.0.1:8000   （可用环境变量 PORT 换端口）
# 对话记录持久化在同目录 conversations.json，服务重启不丢

import json
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()  # 从项目根目录 .env 载入配置

# 配置：密钥只从环境变量读取（写在 .env 里），代码中不出现
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise SystemExit("未设置 OPENAI_API_KEY：请把项目根目录下 .env.example 复制为 .env 并填入密钥")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://ws-ewliqxpcuas25zi7.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
MODEL_NAME = os.getenv("CHAT_MODEL", "qwen4-max")

model = ChatOpenAI(model=MODEL_NAME, api_key=API_KEY, base_url=BASE_URL, timeout=120)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{job}助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "用户输入：{user_input}"),
])

DATA_FILE = Path(__file__).with_name("conversations.json")
MAX_HISTORY = 20  # 每次请求只携带最近 20 条消息（约 10 轮），存储不限量

_conversations: dict[str, dict] = {}


def _load() -> None:
    global _conversations
    if DATA_FILE.exists():
        try:
            _conversations = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[警告] conversations.json 解析失败，从空开始: {e}")
            _conversations = {}


def _save() -> None:
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(_conversations, ensure_ascii=False), encoding="utf-8")
    tmp.replace(DATA_FILE)  # 先写临时文件再替换，避免写一半崩溃损坏数据


_load()

app = FastAPI(title="聊天机器人")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _new_conversation() -> dict:
    cid = uuid.uuid4().hex
    conv = {"id": cid, "title": "新对话", "updated_at": _now(), "messages": []}
    _conversations[cid] = conv
    _save()
    return conv


def _text(content) -> str:
    """兼容 content 为 str 或内容块列表两种形式。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


class ChatRequest(BaseModel):
    conversation_id: str
    message: str


@app.get("/", response_class=HTMLResponse)
async def index():
    return INDEX_HTML.replace("__MODEL_NAME__", MODEL_NAME)


@app.get("/api/conversations")
async def list_conversations():
    items = sorted(_conversations.values(), key=lambda c: c["updated_at"], reverse=True)
    return [{"id": c["id"], "title": c["title"], "updated_at": c["updated_at"],
             "count": len(c["messages"])} for c in items]


@app.post("/api/conversations")
async def create_conversation():
    conv = _new_conversation()
    return {"id": conv["id"], "title": conv["title"]}


@app.get("/api/conversations/{cid}/messages")
async def get_messages(cid: str):
    conv = _conversations.get(cid)
    if conv is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"messages": conv["messages"]}


@app.delete("/api/conversations/{cid}")
async def delete_conversation(cid: str):
    if _conversations.pop(cid, None) is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    _save()
    return {"ok": True}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """流式对话：逐块返回纯文本；结束后把这一轮写入会话并落盘。"""
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="消息不能为空")
    conv = _conversations.get(req.conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="对话不存在")

    stored = conv["messages"]
    history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in stored[-MAX_HISTORY:]
    ]
    prompt_value = prompt.invoke({"job": "聊天", "user_input": user_msg, "chat_history": history})

    async def gen():
        collected: list[str] = []
        try:
            async for chunk in model.astream(prompt_value):
                text = _text(chunk.content)
                if text:
                    collected.append(text)
                    yield text
        except Exception as e:  # 把错误也流给前端，避免界面卡死
            yield f"\n[服务出错] {type(e).__name__}: {e}"
        finally:
            if collected:
                stored.append({"role": "user", "content": user_msg})
                stored.append({"role": "assistant", "content": "".join(collected)})
                if conv["title"] == "新对话":  # 用首条提问自动命名
                    conv["title"] = user_msg[:16]
                conv["updated_at"] = _now()
                _save()

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


INDEX_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>聊天机器人</title>
<style>
  * { box-sizing: border-box; margin: 0; }
  body { font-family: "Segoe UI", "Microsoft YaHei", sans-serif; height: 100vh; display: flex; background: #f0f2f5; }
  aside { width: 250px; background: #16182d; color: #dfe2f0; display: flex; flex-direction: column; padding: 12px; gap: 10px; }
  #new { padding: 11px; border: none; border-radius: 10px; background: #2563eb; color: #fff; font-size: 15px; cursor: pointer; }
  #new:hover { background: #1d4fd0; }
  #list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }
  .item { position: relative; padding: 10px 30px 10px 12px; border-radius: 9px; cursor: pointer; }
  .item:hover { background: #232643; }
  .item.active { background: #2b3057; }
  .item .t { font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding-right: 6px; }
  .item .m { font-size: 11px; color: #8a90b2; margin-top: 3px; }
  .item .del { position: absolute; right: 6px; top: 8px; width: 22px; height: 22px; border: none; border-radius: 6px;
               background: transparent; color: #8a90b2; font-size: 13px; cursor: pointer; display: none; }
  .item:hover .del { display: block; }
  .item .del:hover { background: #4a2740; color: #ff6b81; }
  main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  header { background: #1a1a2e; color: #fff; padding: 14px 20px; font-size: 16px;
           display: flex; justify-content: space-between; align-items: center; }
  header small { color: #9aa0b5; }
  #chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
  .row { display: flex; }
  .row.user { justify-content: flex-end; }
  .bubble { max-width: 72%; padding: 10px 14px; border-radius: 14px; line-height: 1.6;
            white-space: pre-wrap; word-break: break-word; font-size: 15px; }
  .user .bubble { background: #2563eb; color: #fff; border-bottom-right-radius: 4px; }
  .bot .bubble { background: #fff; color: #222; border-bottom-left-radius: 4px; box-shadow: 0 1px 2px rgba(0,0,0,.08); }
  .bar { display: flex; gap: 8px; padding: 14px 20px; background: #fff; border-top: 1px solid #e5e7eb; }
  #msg { flex: 1; padding: 12px 16px; border: 1px solid #d1d5db; border-radius: 10px; font-size: 15px; outline: none; }
  #msg:focus { border-color: #2563eb; }
  .bar button { padding: 0 22px; border: none; border-radius: 10px; font-size: 15px; cursor: pointer; }
  #send { background: #2563eb; color: #fff; }
  #send:disabled { background: #9db6e8; cursor: not-allowed; }
</style>
</head>
<body>
<aside>
  <button id="new">＋ 新建对话</button>
  <div id="list"></div>
</aside>
<main>
  <header><span>🎤 聊天机器人</span><small>模型：__MODEL_NAME__</small></header>
  <div id="chat"></div>
  <div class="bar">
    <input id="msg" placeholder="说点什么…（Enter 发送）" autocomplete="off">
    <button id="send">发送</button>
  </div>
</main>
<script>
let cid = localStorage.getItem("chatbot_cid");
let busy = false;

const chatBox = document.getElementById("chat"),
      listBox = document.getElementById("list"),
      input   = document.getElementById("msg"),
      sendBtn = document.getElementById("send");

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

function fmtTime(s) {
  if (!s) return "";
  const parts = s.split(" ");
  const today = new Date().toLocaleDateString("sv");
  return parts[0] === today ? parts[1].slice(0, 5) : parts[0].slice(5);
}

function addBubble(role, text) {
  const row = document.createElement("div");
  row.className = "row " + role;
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  row.appendChild(b);
  chatBox.appendChild(row);
  chatBox.scrollTop = chatBox.scrollHeight;
  return b;
}

function renderList(list) {
  listBox.innerHTML = "";
  for (const c of list) {
    const it = document.createElement("div");
    it.className = "item" + (c.id === cid ? " active" : "");
    const t = document.createElement("div"); t.className = "t"; t.textContent = c.title;
    const m = document.createElement("div"); m.className = "m"; m.textContent = fmtTime(c.updated_at) + " · " + c.count + " 条";
    const del = document.createElement("button"); del.className = "del"; del.textContent = "✕"; del.title = "删除对话";
    del.onclick = async (e) => {
      e.stopPropagation();
      if (!confirm("删除对话「" + c.title + "」？")) return;
      await fetch("/api/conversations/" + c.id, { method: "DELETE" });
      if (c.id === cid) { localStorage.removeItem("chatbot_cid"); await boot(); }
      else refreshList();
    };
    it.onclick = () => select(c.id);
    it.append(t, m, del);
    listBox.append(it);
  }
}

async function refreshList() { renderList(await api("/api/conversations")); }

async function loadMessages() {
  chatBox.innerHTML = "";
  const d = await api("/api/conversations/" + cid + "/messages");
  for (const m of d.messages) addBubble(m.role === "user" ? "user" : "bot", m.content);
}

async function select(id) {
  if (busy || id === cid) return;
  cid = id;
  localStorage.setItem("chatbot_cid", id);
  refreshList();
  await loadMessages();
}

async function newConversation() {
  if (busy) return;
  const r = await api("/api/conversations", { method: "POST" });
  cid = r.id;
  localStorage.setItem("chatbot_cid", cid);
  chatBox.innerHTML = "";
  await refreshList();
  input.focus();
}

async function send() {
  const text = input.value.trim();
  if (!text || busy) return;
  input.value = "";
  addBubble("user", text);
  const botBubble = addBubble("bot", "…");
  busy = true;
  sendBtn.disabled = true;
  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: cid, message: text })
    });
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    botBubble.textContent = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      botBubble.textContent += decoder.decode(value, { stream: true });
      chatBox.scrollTop = chatBox.scrollHeight;
    }
    await refreshList();  // 刷新自动标题和时间
  } catch (e) {
    botBubble.textContent = "[请求失败] " + e.message;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

async function boot() {
  const list = await api("/api/conversations");
  if (!cid || !list.some(c => c.id === cid)) cid = list.length ? list[0].id : null;
  if (!cid) { const r = await api("/api/conversations", { method: "POST" }); cid = r.id; }
  localStorage.setItem("chatbot_cid", cid);
  renderList(list.length ? list : [{ id: cid, title: "新对话", updated_at: "", count: 0 }]);
  await loadMessages();
}

sendBtn.onclick = send;
document.getElementById("new").onclick = newConversation;
input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.isComposing) send(); });
boot();
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
