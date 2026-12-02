import os
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command
from pydantic import BaseModel, Field
from typing_extensions import NotRequired


model = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://127.0.0.1:11434",
    temperature=0.5,
    reasoning=False,
    num_predict=512,
    keep_alive="30m"
)


class WeatherInput(BaseModel):
    location: str = Field(description="城市名")


class AddInput(BaseModel):
    a: int = Field(description="第一个加数")
    b: int = Field(description="第二个加数")


@tool(args_schema=WeatherInput)
def get_weather(location: str) -> str:
    """获取指定城市的天气"""
    return f"{location}的天气是晴朗的"


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """加法"""
    return a + b


model_with_tools = model.bind_tools([get_weather, add])

SYSTEM_PROMPT = (
    "你是一个助手，可以调用工具完成任务：查天气用 get_weather，加法用 add。"
    "信息不足时直接向用户提问。"
)


class State(TypedDict):
    input: str
    c: NotRequired[int]
    tool_name: NotRequired[str]
    result: NotRequired[str]
    messages: Annotated[list[AnyMessage], add_messages]


def chatbot(state: State) -> dict:
    history = list(state["messages"])
    new_msgs = []
    if not history:
        history.append(SystemMessage(content=SYSTEM_PROMPT))
        new_msgs.append(SystemMessage(content=SYSTEM_PROMPT))
    if state.get("input"):
        human = HumanMessage(content=state["input"])
        history.append(human)
        new_msgs.append(human)

    ai = model_with_tools.invoke(history)
    new_msgs.append(ai)
    update: dict = {"messages": new_msgs, "input": ""}

    if ai.tool_calls:
        call = ai.tool_calls[0]
        print(f"调用工具：{call['name']}，参数：{call['args']}")
        update["tool_name"] = call["name"]
    else:
        update["result"] = ai.content
        update["tool_name"] = ""
    return update


def get_weather_node(state: State) -> dict:
    call = state["messages"][-1].tool_calls[0]
    out = get_weather.invoke(call["args"])
    return {
        "messages": [ToolMessage(content=str(out), tool_call_id=call["id"])],
        "result": str(out)
    }


def add_node(state: State) -> dict:
    call = state["messages"][-1].tool_calls[0]
    a, b = call["args"]["a"], call["args"]["b"]
    old_c = state.get("c", 0)
    new_c = old_c + a + b
    msg = f"{a}+{b}={a + b}，当前累计c = {new_c}"
    return {
        "messages": [ToolMessage(content=msg, tool_call_id=call["id"])],
        "result": msg,
        "c": new_c
    }


def human_node(state: State):
    last_ai_msg = state["messages"][-1]
    user_answer = interrupt({"question": last_ai_msg.content})
    return Command(
        update={
            "messages": [HumanMessage(content=user_answer)],
            "result": user_answer
        },
        goto="chatbot"
    )


def is_ask_question(text: str) -> bool:
    return text.strip().endswith("？") or text.strip().endswith("?")


def cond_edge(state: State) -> str:
    name = state.get("tool_name", "")
    if name in ("get_weather", "add"):
        return name
    last_result = state.get("result", "")
    if is_ask_question(last_result):
        return "human"
    return END


def build_graph():
    graph = StateGraph(State)
    graph.add_node("chatbot", chatbot)
    graph.add_node("get_weather", get_weather_node)
    graph.add_node("add", add_node)
    graph.add_node("human", human_node)

    graph.add_edge(START, "chatbot")
    graph.add_conditional_edges(
        "chatbot",
        cond_edge,
        ["get_weather", "add", "human", END]
    )
    graph.add_edge("get_weather", "chatbot")
    graph.add_edge("add", "chatbot")
    return graph


def draw_graph(app, output_path="langgraph_flow.png"):
    """生成和截图一样的 LangGraph 原生流程图，自动创建目录"""
    print("正在生成流程图...")
    dir_name = os.path.dirname(output_path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
        print(f"自动创建目录：{dir_name}")

    png_data = app.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(png_data)
    print(f"流程图已保存到: {output_path}")


def start_chat_service(app, config):
    print("=== 聊天机器人已启动（输入 退出 结束）===")
    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input or user_input in ("退出", "quit", "exit"):
            break

        snapshot = app.get_state(config)
        if snapshot.next:
            res = app.invoke(Command(resume=user_input), config=config)
        else:
            res = app.invoke({"input": user_input}, config=config)

        print("机器人:", res.get("result", "（无输出）"))


if __name__ == "__main__":
    MYSQL_CONN = "mysql://root:da123456@127.0.0.1:13306/langgraph"

    graph = build_graph()

    with PyMySQLSaver.from_conn_string(MYSQL_CONN) as checkpointer:
        checkpointer.setup()
        app = graph.compile(checkpointer=checkpointer)
        cfg = {"configurable": {"thread_id": "1"}}

        # 这里可以写你原来的路径，函数会自动建文件夹
        # draw_graph(app, output_path=r"20261202/langgraph_flow.png")

        start_chat_service(app, cfg)
