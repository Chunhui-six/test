### 多Agent协同 - 对话式作业助手（独立数据库存储）

import os
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph.message import add_messages, AnyMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
import pymysql

MYSQL_CONN_MAIN = "mysql://root:da123456@127.0.0.1:13306/langgraph_main"

model = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://127.0.0.1:11434",
    temperature=0.5,
    reasoning=False,
    num_predict=512,
    keep_alive="30m"
)

agent_lst = ['语文', '数学', '英语', '物理']
MYSQL_CONN_SUBJECT = {
    '语文': "mysql://root:da123456@127.0.0.1:13306/langgraph_chinese"
}

def create_databases():
    """创建所有需要的数据库"""
    conn = pymysql.connect(host='127.0.0.1', port=13306, user='root', password='da123456')
    try:
        with conn.cursor() as cursor:
            for db_name in ['langgraph_main', 'langgraph_chinese']:
                cursor.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
                print(f"数据库 {db_name} 已就绪")
        conn.commit()
    finally:
        conn.close()

create_databases()

chain_dict = {}
for idx, agent_name in enumerate(agent_lst):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"你是一个专业的{agent_name}作业助手，根据用户的问题生成{agent_name}作业和答案。"),
        MessagesPlaceholder(variable_name="messages")
    ])
    chain_dict[idx] = prompt | model

class SubjectState(TypedDict):
    subject: str
    question: str
    answer: str
    # 不用 add 归约器：子图按对话 thread 持久化，add 会让历次科目累积，导致路由到旧科目
    identified_subjects: list[str]

class MainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    city: str
    results: Annotated[list[str], add]
    identified_subjects: Annotated[list[str], add]

def subject_condition_edge(state: SubjectState) -> str:
    identified_subjects = state.get("identified_subjects", [])
    if not identified_subjects:
        return "no_subject"
    
    # 只处理第一个识别的科目
    subject_map = {"数学": "node_math", "语文": "node_chinese", "英语": "node_english", "物理": "node_physics"}
    for subject in identified_subjects:
        if subject in subject_map:
            return subject_map[subject]
    return "no_subject"

def create_subject_subgraph():
    """创建科目子图 - 包含识别和回答，统一使用一个数据库"""
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_SUBJECT['语文']) as checkpointer:
        checkpointer.setup()
        subject_graph = StateGraph(SubjectState)
        
        # 节点1：识别科目
        subject_graph.add_node("node_identify", lambda s: {
            "identified_subjects": node_identify_subjects_logic(s.get("question", ""))
        })
        
        # 节点2-5：各科目回答节点（复用之前的逻辑）
        subject_graph.add_node("node_math", lambda s: {
            "answer": f"【数学作业】\n{chain_dict[1].invoke([('human', s['question'])])[0].content}"
        })
        subject_graph.add_node("node_chinese", lambda s: {
            "answer": f"【语文作业】\n{chain_dict[0].invoke([('human', s['question'])])[0].content}"
        })
        subject_graph.add_node("node_english", lambda s: {
            "answer": f"【英语作业】\n{chain_dict[2].invoke([('human', s['question'])])[0].content}"
        })
        subject_graph.add_node("node_physics", lambda s: {
            "answer": f"【物理作业】\n{chain_dict[3].invoke([('human', s['question'])])[0].content}"
        })
        subject_graph.add_node("no_subject", lambda s: {
            "answer": "无法识别有效的科目"
        })
        
        # 边
        subject_graph.add_edge(START, "node_identify")
        subject_graph.add_conditional_edges(
            "node_identify",
            subject_condition_edge,
            ["node_math", "node_chinese", "node_english", "node_physics", "no_subject"]
        )
        subject_graph.add_edge("node_math", END)
        subject_graph.add_edge("node_chinese", END)
        subject_graph.add_edge("node_english", END)
        subject_graph.add_edge("node_physics", END)
        subject_graph.add_edge("no_subject", END)
        
        return subject_graph.compile(checkpointer=checkpointer)

# 预编译子图
compiled_subject_graph = create_subject_subgraph()

def node_identify_subjects_logic(question: str) -> list:
    """科目识别的逻辑"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"你是科目识别助手。可选科目: {', '.join(agent_lst)}。根据问题返回需要的科目名称，用逗号分隔。无法确定返回'无法识别'。"),
        ("human", "用户问题: {question}")
    ])
    response = model.invoke(prompt.format_messages(question=question))
    identified = response.content.strip()
    subjects = [s for s in agent_lst if s in identified]
    return subjects

@tool
def get_weather(city: str) -> str:
    """获取城市天气信息"""
    return f"{city}的天气是晴朗的，温度25度。"

model_with_tools = model.bind_tools([get_weather])

def node_main1(state: MainState) -> MainState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个智能助手。问天气调用get_weather工具，问作业转科目识别节点，其他问题直接回答。"),
        MessagesPlaceholder(variable_name="messages")
    ])
    response = model_with_tools.invoke(prompt.format_messages(messages=state["messages"]))
    if response.tool_calls:
        return {"messages": [response]}
    return {"messages": [response], "identified_subjects": []}

def node_main2(state: MainState) -> MainState:
    """执行工具调用，结果写回消息后返回主图，由主节点生成最终回复"""
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None)
    if not tool_calls:
        return {"messages": [], "results": ["无法获取天气信息"]}

    tool_messages = []
    contents = []
    for tool_call in tool_calls:
        if tool_call["name"] == "get_weather":
            # 传入完整 ToolCall，返回带 tool_call_id 的 ToolMessage
            result = get_weather.invoke(tool_call)
        else:
            result = ToolMessage(
                content=f"未知工具: {tool_call['name']}",
                tool_call_id=tool_call["id"]
            )
        tool_messages.append(result)
        contents.append(result.content)
    return {"messages": tool_messages, "results": contents}

def node_subject_handler(state: MainState, config: RunnableConfig) -> MainState:
    """主图中的科目处理节点 - 调用预编译的子图，结果写回消息后返回主图"""
    user_question = state["messages"][-1].content if state["messages"] else ""
    subject_state = {
        "subject": "",
        "question": user_question,
        "answer": "",
        "identified_subjects": []
    }
    # 子图自带 checkpointer，手动调用时 config 不会自动透传，必须显式传 thread_id
    main_thread_id = config.get("configurable", {}).get("thread_id", "default")
    sub_config = {"configurable": {"thread_id": f"{main_thread_id}:subject"}}
    result = compiled_subject_graph.invoke(subject_state, config=sub_config)
    answer = result.get("answer", "")
    return {"messages": [AIMessage(content=answer)], "results": [answer]}


def main_condition_edge(state: MainState) -> str:
    """主图条件边：工具调用走 node_main2，用户提问作业走 node_subject，其余结束"""
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "node_main2"
    # 只有最新的用户消息才触发科目识别，避免子图结果回灌后再次进入 node_subject
    if isinstance(last_msg, HumanMessage) and any(sub in last_msg.content for sub in agent_lst):
        return "node_subject"
    return END

def main_graph_mode():
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_MAIN) as main_checkpointer:
        main_checkpointer.setup()
        main_graph = StateGraph(MainState)
        main_graph.add_node("node_main1", node_main1)
        main_graph.add_node("node_main2", node_main2)
        main_graph.add_node("node_subject", node_subject_handler)

        main_graph.add_edge(START, "node_main1")
        main_graph.add_conditional_edges(
            "node_main1",
            main_condition_edge,
            ["node_main2", "node_subject", END]
        )
        # 工具结果拿到后同样回到主图，不直接结束
        main_graph.add_edge("node_main2", "node_main1")
        # 子图结果拿到后回到主图，由主节点继续处理，不直接结束
        main_graph.add_edge("node_subject", "node_main1")

        return main_graph.compile(checkpointer=main_checkpointer)

def draw_graph(app, output_path="langgraph_flow.png"):
    print("正在生成流程图...")
    dir_name = os.path.dirname(output_path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    png_data = app.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(png_data)
    print(f"流程图已保存到: {output_path}")

def start_chat():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print("正在初始化数据库连接...")
    app = main_graph_mode()
    draw_graph(app, output_path=os.path.join(script_dir, "langgraph_flow.png"))
    config = {"configurable": {"thread_id": "1"}}
    
    print("=" * 50)
    print("多Agent协同对话系统已启动")
    print("  - 主图记忆: langgraph_main 数据库")
    print("  - 科目子图记忆: langgraph_chinese 数据库")
    print("  - 输入 '退出' 结束对话")
    print("=" * 50)
    
    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input or user_input in ("退出", "quit", "exit"):
            print("再见！")
            break
        try:
            result = app.invoke(
                {"messages": [HumanMessage(content=user_input)], "city": "北京", "results": [], "identified_subjects": []},
                config=config
            )
            # 主图返回后最后一条消息才是最终回复
            last_msg = result["messages"][-1] if result["messages"] else None
            if isinstance(last_msg, AIMessage) and last_msg.content:
                print(f"\n助手: {last_msg.content}")
            elif result.get("results"):
                print(f"\n助手:\n{chr(10).join(result['results'])}")
        except Exception as e:
            print(f"发生错误: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    start_chat()
