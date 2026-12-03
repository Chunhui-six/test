### 多Agent协同 - 对话式作业助手（独立数据库存储）

import os
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph.message import add_messages, AnyMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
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
    '语文': "mysql://root:da123456@127.0.0.1:13306/langgraph_chinese",
    '数学': "mysql://root:da123456@127.0.0.1:13306/langgraph_math",
    '英语': "mysql://root:da123456@127.0.0.1:13306/langgraph_english",
    '物理': "mysql://root:da123456@127.0.0.1:13306/langgraph_physics"
}

def create_databases():
    """创建所有需要的数据库"""
    conn = pymysql.connect(host='127.0.0.1', port=13306, user='root', password='da123456')
    try:
        with conn.cursor() as cursor:
            for db_name in ['langgraph_main', 'langgraph_chinese', 'langgraph_math', 'langgraph_english', 'langgraph_physics']:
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

class MainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    city: str
    results: Annotated[list[str], add]
    identified_subjects: Annotated[list[str], add]

def node_math(state: MainState) -> MainState:
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_SUBJECT['数学']) as checkpointer:
        checkpointer.setup()
        math_graph = StateGraph(SubjectState)
        math_graph.add_node("do_math", lambda s: {"answer": f"【数学作业】\n{chain_dict[1].invoke([('human', s['question'])])[0].content}"})
        math_graph.add_edge(START, "do_math")
        math_graph.add_edge("do_math", END)
        subject_state = {"subject": "数学", "question": state["messages"][-1].content, "answer": ""}
        result = math_graph.compile(checkpointer=checkpointer).invoke(subject_state)
        return {"results": [result.get("answer", "")]}

def node_chinese(state: MainState) -> MainState:
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_SUBJECT['语文']) as checkpointer:
        checkpointer.setup()
        chinese_graph = StateGraph(SubjectState)
        chinese_graph.add_node("do_chinese", lambda s: {"answer": f"【语文作业】\n{chain_dict[0].invoke([('human', s['question'])])[0].content}"})
        chinese_graph.add_edge(START, "do_chinese")
        chinese_graph.add_edge("do_chinese", END)
        subject_state = {"subject": "语文", "question": state["messages"][-1].content, "answer": ""}
        result = chinese_graph.compile(checkpointer=checkpointer).invoke(subject_state)
        return {"results": [result.get("answer", "")]}

def node_english(state: MainState) -> MainState:
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_SUBJECT['英语']) as checkpointer:
        checkpointer.setup()
        english_graph = StateGraph(SubjectState)
        english_graph.add_node("do_english", lambda s: {"answer": f"【英语作业】\n{chain_dict[2].invoke([('human', s['question'])])[0].content}"})
        english_graph.add_edge(START, "do_english")
        english_graph.add_edge("do_english", END)
        subject_state = {"subject": "英语", "question": state["messages"][-1].content, "answer": ""}
        result = english_graph.compile(checkpointer=checkpointer).invoke(subject_state)
        return {"results": [result.get("answer", "")]}

def node_physics(state: MainState) -> MainState:
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_SUBJECT['物理']) as checkpointer:
        checkpointer.setup()
        physics_graph = StateGraph(SubjectState)
        physics_graph.add_node("do_physics", lambda s: {"answer": f"【物理作业】\n{chain_dict[3].invoke([('human', s['question'])])[0].content}"})
        physics_graph.add_edge(START, "do_physics")
        physics_graph.add_edge("do_physics", END)
        subject_state = {"subject": "物理", "question": state["messages"][-1].content, "answer": ""}
        result = physics_graph.compile(checkpointer=checkpointer).invoke(subject_state)
        return {"results": [result.get("answer", "")]}

def condition_edge(state: MainState) -> str:
    subjects = state.get("identified_subjects", [])
    if not subjects:
        return END
    subject_map = {"数学": "node_math", "语文": "node_chinese", "英语": "node_english", "物理": "node_physics"}
    for subject in subjects:
        if subject in subject_map:
            return subject_map[subject]
    return END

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
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        result = get_weather.invoke(last_msg.tool_calls[0]["args"])
        return {"messages": [result], "results": [result]}
    return {"messages": [], "results": ["无法获取天气信息"]}

def node_identify_subjects(state: MainState) -> MainState:
    user_question = state["messages"][-1].content if state["messages"] else ""
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"你是科目识别助手。可选科目: {', '.join(agent_lst)}。根据问题返回需要的科目名称，用逗号分隔。无法确定返回'无法识别'。"),
        ("human", "用户问题: {question}")
    ])
    response = model.invoke(prompt.format_messages(question=user_question))
    identified = response.content.strip()
    subjects = [s for s in agent_lst if s in identified]
    return {"identified_subjects": subjects}

def node_aggregate(state: MainState) -> MainState:
    return {"results": state.get("results", [])}

def main_graph_mode():
    with PyMySQLSaver.from_conn_string(MYSQL_CONN_MAIN) as main_checkpointer:
        main_checkpointer.setup()
        main_graph = StateGraph(MainState)
        main_graph.add_node("node_main1", node_main1)
        main_graph.add_node("node_main2", node_main2)
        main_graph.add_node("node_identify", node_identify_subjects)
        main_graph.add_node("node_math", node_math)
        main_graph.add_node("node_chinese", node_chinese)
        main_graph.add_node("node_english", node_english)
        main_graph.add_node("node_physics", node_physics)
        main_graph.add_node("node_aggregate", node_aggregate)

        main_graph.add_edge(START, "node_main1")
        main_graph.add_conditional_edges(
            "node_main1",
            lambda s: "node_main2" if (hasattr(s["messages"][-1], 'tool_calls') and s["messages"][-1].tool_calls) else ("node_identify" if any(sub in s["messages"][-1].content for sub in agent_lst) else END),
            ["node_main2", "node_identify", END]
        )
        main_graph.add_edge("node_main2", END)
        main_graph.add_conditional_edges("node_identify", condition_edge, ["node_math", "node_chinese", "node_english", "node_physics", END])
        main_graph.add_edge("node_math", "node_aggregate")
        main_graph.add_edge("node_chinese", "node_aggregate")
        main_graph.add_edge("node_english", "node_aggregate")
        main_graph.add_edge("node_physics", "node_aggregate")
        main_graph.add_edge("node_aggregate", END)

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
    print("正在初始化数据库连接...")
    app = main_graph_mode()
    draw_graph(app, output_path=r"20261203/langgraph_flow.png")
    config = {"configurable": {"thread_id": "1"}}
    
    print("=" * 50)
    print("多Agent协同对话系统已启动")
    print("  - 主图记忆: langgraph_main 数据库")
    print("  - 科目记忆:")
    for subject, conn in MYSQL_CONN_SUBJECT.items():
        print(f"    - {subject}: {conn.split('/')[-1]}")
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
            if result.get("results"):
                print(f"\n助手:\n{chr(10).join(result['results'])}")
            else:
                last_msg = result["messages"][-1] if result["messages"] else None
                if last_msg:
                    print(f"\n助手: {last_msg.content}")
        except Exception as e:
            print(f"发生错误: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    start_chat()