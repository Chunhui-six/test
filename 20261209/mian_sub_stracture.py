import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain.agents.middleware import (
    wrap_model_call,
    wrap_tool_call,
    ModelRequest,
    ModelResponse,
    SummarizationMiddleware,
    dynamic_prompt
    )
from typing import Callable,Literal
from langchain.agents import create_agent
from pydantic import BaseModel, Field
from langgraph.types import Command
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.prebuilt.tool_node import ToolCallRequest  # wrap_tool_call 的 request 类型
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from typing import TypedDict, Annotated
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from dataclasses import replace
# 实现主从架构并实现动态更改提示词

load_dotenv(".env")
api_key = os.getenv("deepseek_API_KEY")
base_url = os.getenv("deepseek_BASE_URL")
main_model = ChatOpenAI(
    model="deepseek-flash",
    api_key=api_key,
    base_url=base_url,
)
sub_model = ChatOllama(
    model="qwen3.5:9b",
    api_key='111',
    base_url='http://localhost:11434',
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}



tool_list = {'user1':{"get_weather","calculate"}}

@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：未知天气")

@tool
def calculate(expression: str) -> str:
    """计算只含有数字和运算符的表达式。"""
    allowed = set("0123456789+-*/().")
    if not expression or any(c not in allowed for c in expression):
        return "无效的表达式,只能包含数字和运算符"  
    return str(eval(expression, {"__builtins__": {}}, {})) # 限制表达式只能包含数字和运算符,内置函数被禁用，局部变量被禁用


@wrap_model_call
def retry_submodel(request: ModelRequest,handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    error_count = 0
    for _ in range(3):
        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            if error_count >= 3:
                print("子模型调用失败，尝试降级到主模型")
                request = request.override(model=main_model)
                res = handler(request)
                return res
            continue


# 旧签名（有 bug，保留对照）:
# def retry_subtool(request: ModelRequest,handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
# 解析:
#   1. @wrap_tool_call 的 request 是 ToolCallRequest，不是 ModelRequest；
#      它只有 tool_call / tool / state / runtime 四个字段。
#   2. 工具名在 request.tool_call["name"]，调用 id 在 request.tool_call["id"]，
#      原代码的 request.tool_name / request.tool_call_id 都会 AttributeError。
#   3. runtime.context 默认是 None，直接 .get 会崩；要先用 or {} 兜底。
@wrap_tool_call
def retry_subtool(request: ToolCallRequest, handler) -> ToolMessage:
    context = request.runtime.context or {}          # 旧: context = request.runtime.context
    user_id = context.get("user_id")
    tool_name = request.tool_call["name"]            # 旧: request.tool_name
    tool_call_id = request.tool_call["id"]           # 旧: request.tool_call_id
    if user_id in tool_list and tool_name in tool_list[user_id]:
        error_count = 0
        for i in range(3):
            try:
                res = handler(request)
                return res
            except Exception as e:
                error_count += 1
                if error_count >= 3:
                    # 旧: ToolMessage(content=e, ...) —— content 必须是字符串
                    return ToolMessage(content=str(e), tool_call_id=tool_call_id)
    else:
        return ToolMessage(content="工具调用异常", tool_call_id=tool_call_id)

@dynamic_prompt
def sub_system_prompt(request: ModelRequest) -> str:
    # 旧代码（有 bug，保留对照）:
    # state = request.state.get("user_id")
    # messages = state.get("messages",[])
    # 解析: request.state 本身就是状态字典，user_id 是 runtime.context 里的量，
    #       不在 state 里。原写法把 state 变成了 None（或字符串），再 .get 必然报错。
    messages = request.state.get("messages", [])

    # 旧代码（有 bug，保留对照）:
    # tool_calls = []
    # for msg in messages:
    #     if getattr(msg, "tool_calls", None) or []:
    #         tool_calls.extend(msg.tool_calls)
    # if ["get_weather"] in tool_calls: ...
    # 解析: msg.tool_calls 里存的是 ToolCall 字典（含 name / args / id），
    #       不是字符串列表，所以 ["get_weather"] in tool_calls 永远为 False，
    #       动态提示词实际从来没切换过。应取 call["name"] 再判断。
    tool_names = [
        call["name"]
        for msg in messages
        for call in (getattr(msg, "tool_calls", None) or [])
    ]

    # 关键点: @dynamic_prompt 返回的字符串会“替换” create_agent 的 system_prompt。
    # 旧代码直接返回新字符串，把下面 create_agent 里传的基础人设弄丢了。
    # 这里先把 request.system_prompt（即原始 system_prompt）接回来。
    base = request.system_prompt or "你是从智能体。"

    if "get_weather" in tool_names:          # 旧: if ["get_weather"] in tool_calls:
        return base + "\n你是一个天气查询智能体，只能调用get_weather工具。"
    if "calculate" in tool_names:            # 旧: if ["calculate"] in tool_calls:
        return base + "\n你是一个计算智能体，只能调用calculate工具。"
    return base + "\n你是一个从智能体，只能调用get_weather和calculate工具。如果用户问题中包含其他工具调用，你需要拒绝调用。"



worker_agent = create_agent(
    model=sub_model,
    tools=[get_weather,calculate],
    middleware=[retry_submodel,retry_subtool, sub_system_prompt],
    system_prompt="你是从智能体。完成交给你的这一项任务，调用工具后，用简短中文给出最终答案。"
)


class Todo(BaseModel):
    content: str = Field(description="待办事项的内容")
    # 旧版本 Literal 里写了 "已完成"，却漏了 STATUS_ALIAS 支持的 "正在进行"；
    # 这里把两种中文写法都补全，保证工具参数 schema 和校验表一致。
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行 in_progress 进行中 completed 完成")

def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    return Command(update=update)

@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    board = render_todos(validated)
    return _reply(board, tool_call_id, todos=validated, rounds_since_todo=0)


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("Error: prompt is required", tool_call_id)
    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            return _reply("没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。", tool_call_id)
        return _reply("in_progress 的任务超过一个，无法执行。", tool_call_id)

    print("\n[Subagent started]")
    # 旧代码没有给从智能体传 context:
    #     result = worker_agent.invoke({"messages": [...]}, config={...})
    # 解析: 从智能体的 retry_subtool 要读 runtime.context["user_id"] 做工具白名单。
    #       不传 context 时 runtime.context 是 None，白名单校验直接崩。
    #       这里把主智能体 context 里的 user_id 透传下去（没有就用 "user1"）。
    user_id = (runtime.context or {}).get("user_id", "user1")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
        context={"user_id": user_id},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
    print("[Subagent done]")
    return _reply(_final_text(result["messages"]), tool_call_id)


@wrap_model_call
def retry_model(request: ModelRequest,handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    error_count = 0
    for _ in range(3):
        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            if error_count >= 3:
                print("降级到子模型")
                request = request.override(model=sub_model)
                res = handler(request)
                return res
            continue

# ===== 旧版 _stamp_rounds（有 bug，保留对照）=====
# def _stamp_rounds(result, rounds: int, reminder=None):
#     """把轮次计数写进工具节点的返回值。工具返回 Command 时，节点返回的是 Command 列表。"""
#     if isinstance(result, dict): ...
#     for item in result:        # 把 result 当成 Command 列表遍历
#         ...
#     return stamped             # 返回列表
#
# 解析: 旧版是从手写 StateGraph 的“整个 tools 节点”搬过来的：
#       那个节点一次执行一批工具，返回值是 dict 或 Command 列表。
#       但在 create_agent 里，@wrap_tool_call 一次只包“一个”工具调用，
#       handler(request) 返回的是单个 ToolMessage 或 Command，
#       再按列表遍历就会 TypeError，而且中间件只能返回一个结果，不能返回列表。
#       所以新版把它改成“合并进单个 Command”：
#       ToolMessage  -> 包成 Command（只有 Command 能顺带写 rounds_since_todo）
#       Command      -> 在原 update 上追加 rounds_since_todo / 提醒
# ===== 新版 =====
def _stamp_rounds(result, rounds: int, reminder: HumanMessage | None = None) -> Command:
    """把轮次计数（和提醒）合并进单次工具调用的结果，返回一个 Command。"""
    if isinstance(result, Command) and isinstance(result.update, dict):
        update = dict(result.update)
        messages = list(update.get("messages") or [])
    else:
        update = {}
        messages = [result]

    if reminder:
        messages.append(reminder)
    update["messages"] = messages
    update["rounds_since_todo"] = rounds
    return Command(update=update)


@wrap_tool_call
# 旧签名（有 bug，保留对照）:
# def retry_tool(request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
# 解析: @wrap_tool_call 拿到的是 ToolCallRequest；而且旧函数体把 request 当
#       dict / 可迭代对象处理（`for item in request`），ToolCallRequest 两者都不是，
#       第一次工具调用就 TypeError。更严重的是旧函数体从头到尾都没有调用
#       handler(request)，也就是说工具根本不会被执行。
def retry_tool(request: ToolCallRequest, handler) -> ToolMessage | Command:
    """执行工具。连续 3 轮没有 todo_write 时，在工具结果后追加提醒。"""
    # 1) 先真正执行工具，拿到 ToolMessage 或 Command
    result = handler(request)

    # 2) todo_write 自己会在 Command 里把 rounds_since_todo 置 0，直接放行
    if request.tool_call["name"] == "todo_write":
        return result

    # 3) 其他工具：轮次 +1；连续 3 轮没更新 todo 就追加一条提醒
    #    旧: rounds = request.runtime.state.get(...) —— 此处用 request.state 即可
    #    旧: 用消息列表里有没有 name=="todo_write" 来判断，这里直接看本次工具名
    rounds = request.state.get("rounds_since_todo", 0) + 1
    reminder = None
    if rounds >= 3:
        reminder = HumanMessage(content="<reminder>Update your todos.</reminder>")
        rounds = 0
    return _stamp_rounds(result, rounds, reminder)
    

@dynamic_prompt
def dy_system_prompt(request: ModelRequest) -> str:
    state = request.state
    messages = state.get("messages", [])
    tool_calls = []
    tool_results = []
    for msg in messages:
        if getattr(msg, "tool_calls", None) or []:
            tool_calls.extend(msg.tool_calls)
        if getattr(msg, "type", "") == "tool":
            # 旧代码: tool_results.extend(msg)
            # 解析: BaseMessage 恰好是可迭代的（迭代出来是一堆 (字段名, 值) 元组），
            #       用 extend 会把消息“拆碎”塞进列表。这里只需要记录“有工具结果”，
            #       应该用 append 放入整条 ToolMessage。
            tool_results.append(msg)

    # 旧代码: parts = ["你是智能助手，拥有工具调用能力，遵守下面规则："]
    # 解析: @dynamic_prompt 的返回值会替换 create_agent 的 system_prompt，
    #       旧代码把 MASTER_PROMPT 整个覆盖掉了，主智能体就不知道
    #       todo_write / task 的用法。这里把原 system_prompt 接回来，
    #       再在后面动态追加“当前阶段”的规则。
    parts = [request.system_prompt or "你是智能助手，拥有工具调用能力，遵守下面规则："]
    # 分支1：还没有任何工具调用，判断是否需要工具
    if not tool_calls:
        parts.append("""
1. 先评估用户问题：
   - 如果该问题必须依赖外部工具、实时数据、知识库才能回答：输出工具调用，不要直接编造答案；
   - 如果不需要工具就能直接准确回答：直接给出回答，不要强行调用工具。
""")
    # 分支2：已经发起工具调用，但还没有拿到结果
    elif tool_calls and not tool_results:
        parts.append("你已经发起工具调用，等待工具返回结果，不要重复发起无意义的工具调用，不要提前编造结论。")
    # 分支3：工具已经返回结果
    elif tool_results:
        parts.append("""
工具已经返回结果：
- 基于工具返回的原始内容整理、解释给用户；
- 如果工具结果为空/失败，如实告知用户，不要自行补充信息；
- 不需要继续调用工具时，直接输出自然语言答案。
""")

    # 通用不变约束（全程生效）
    parts.append("""
约束：
- 调用工具时，参数严格按照工具定义填写；
- 禁止编造不存在的工具、伪造工具返回内容；
- 工具不支持、信息不足时，如实说明，不要瞎猜。
""")

    return "\n".join(parts)

class DuoState(TypedDict):
    messages: Annotated[list, add_messages]
    todos: list[dict]
    rounds_since_todo: int

MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""
checkpointer = InMemorySaver()

agent = create_agent(
    model=main_model,
    tools=[todo_write, task],
    middleware=[retry_model, retry_tool, dy_system_prompt],
    system_prompt=MASTER_PROMPT,
    state_schema=DuoState,
    debug=True,
    checkpointer=checkpointer,


)

def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")

if __name__ == "__main__":
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in agent.stream(
        {
            "messages": [HumanMessage(content=question)],
            "todos": [],
            "rounds_since_todo": 0,
        },
        stream_mode="updates",
        config={"configurable": {"thread_id": "user_001"}},
        # 新增: 把 user_id 作为运行上下文传进去，task 工具再透传给从智能体，
        #       从智能体的 retry_subtool 才能读到 context["user_id"] 做白名单校验。
        context={"user_id": "user1"},
    ):
        for node, update in event.items():
            print(f"\n[{node}]")
            # 旧代码（有 bug，保留对照）:
            # if "todos" in update:
            #     print(render_todos(update["todos"]))
            # if update.get("messages"):
            #     _show(update["messages"][-1])
            # 解析: create_agent 的节点返回的是 Command 列表，
            #       stream_mode="updates" 里对应的 update 可能是 list 而不是 dict，
            #       直接 update.get(...) 会 AttributeError。
            #       这里统一成列表后逐段处理。
            parts = [update] if isinstance(update, dict) else update
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if "todos" in part:
                    print(render_todos(part["todos"]))
                if part.get("messages"):
                    _show(part["messages"][-1])