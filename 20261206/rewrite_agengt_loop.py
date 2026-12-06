### 多Agent协同 - 对话式作业助手（独立数据库存储）

import os
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, RemoveMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph.message import add_messages, AnyMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from langgraph.types import Send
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
# 所有科目 Agent 共用一个子图数据库，不再单独叫“语文”
MYSQL_CONN_SUBJECT = "mysql://root:da123456@127.0.0.1:13306/langgraph_subject"

def create_databases():
    """创建所有需要的数据库"""
    conn = pymysql.connect(host='127.0.0.1', port=13306, user='root', password='da123456')
    try:
        with conn.cursor() as cursor:
            for db_name in ['langgraph_main', 'langgraph_subject']:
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
    # 多个科目并行回答，用 add 归约器汇总
    answers: Annotated[list[str], add]
    # 不用 add 归约器：避免历次识别结果累积导致路由到旧科目
    identified_subjects: list[str]

class MainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    city: str
    results: Annotated[list[str], add]
    # 由 node_main1 用模型识别出的科目，作为路由依据；每轮覆盖
    identified_subjects: list[str]
    # 本轮用户问题是否已经进入过科目子图，防止回主图后再次触发
    subject_done: bool

SUBJECT_NODE_MAP = {"语文": "node_chinese", "数学": "node_math", "英语": "node_english", "物理": "node_physics"}


def continue_to_subjects(state: SubjectState):
    """所有识别出的科目并行分发给对应节点（Send fan-out）"""
    subjects = [s for s in state.get("identified_subjects", []) if s in SUBJECT_NODE_MAP]
    if not subjects:
        print("[科目识别] 无匹配科目，路由到: no_subject", flush=True)
        return "no_subject"
    print(f"[科目识别] 并行调用科目节点: {subjects}", flush=True)
    return [Send(SUBJECT_NODE_MAP[s], {"question": state["question"]}) for s in subjects]

def create_checkpointer(conn_string: str) -> PyMySQLSaver:
    """创建常驻 checkpointer。

    from_conn_string 是 contextmanager，退出 with 会关闭连接；
    如果从 with 里 return 编译后的图，后续 invoke 时会报
    pymysql.err.InterfaceError: (0, '')，所以这里手动建立长连接。
    """
    conn = pymysql.connect(**PyMySQLSaver.parse_conn_string(conn_string), autocommit=True)
    checkpointer = PyMySQLSaver(conn)
    checkpointer.setup()
    return checkpointer


SUBJECT_CHAIN_INDEX = {"语文": 0, "数学": 1, "英语": 2, "物理": 3}


def node_identify(state: SubjectState) -> SubjectState:
    """子图节点：识别科目（主图已识别时直接复用，不再调用模型）"""
    if state.get("identified_subjects"):
        print(f"[科目识别] 复用主图识别结果: {state['identified_subjects']}", flush=True)
        return {}
    question = state.get("question", "")
    print(f"[科目识别] 开始识别，问题: {question}", flush=True)
    subjects = node_identify_subjects_logic(question)
    print(f"[科目识别] 识别结果: {subjects}", flush=True)
    return {"identified_subjects": subjects}


def make_subject_answer_node(subject_name: str):
    """生成某个科目的回答节点，调用前打印日志方便观察"""
    def node(state: SubjectState) -> SubjectState:
        print(f"[{subject_name}] 开始调用 {subject_name} Agent 生成作业和答案...", flush=True)
        # chain 是 prompt | model，invoke 直接返回 AIMessage
        answer = chain_dict[SUBJECT_CHAIN_INDEX[subject_name]].invoke(
            [('human', state['question'])]
        ).content
        print(f"[{subject_name}] 生成完成", flush=True)
        return {"answers": [f"【{subject_name}作业】\n{answer}"]}
    return node


def create_subject_subgraph():
    """创建科目子图 - 包含识别和回答，统一使用一个数据库"""
    checkpointer = create_checkpointer(MYSQL_CONN_SUBJECT)
    subject_graph = StateGraph(SubjectState)

    # 节点1：识别科目
    subject_graph.add_node("node_identify", node_identify)

    # 节点2-5：各科目回答节点（复用之前的逻辑）
    subject_graph.add_node("node_math", make_subject_answer_node("数学"))
    subject_graph.add_node("node_chinese", make_subject_answer_node("语文"))
    subject_graph.add_node("node_english", make_subject_answer_node("英语"))
    subject_graph.add_node("node_physics", make_subject_answer_node("物理"))
    subject_graph.add_node("no_subject", lambda s: {
        "answers": ["无法识别有效的科目"]
    })

    # 边
    subject_graph.add_edge(START, "node_identify")
    subject_graph.add_conditional_edges(
        "node_identify",
        continue_to_subjects,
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
    """科目识别的逻辑：按学科领域分类，支持多选，不要求是'作业'"""
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"你是学科分类助手。可选学科: {', '.join(agent_lst)}。\n"
         "判断用户问题涉及哪些学科知识（可多选）。只要问题与某学科的内容相关就输出该学科。\n"
         "只输出学科名称，用逗号分隔，不要任何解释；都不相关时输出“无”。\n"
         "示例：\n"
         "问题：古代有没有写雾的诗？雾霾是怎么产生的？\n"
         "输出：语文,物理\n"
         "问题：帮我检查这段英文语法\n"
         "输出：英语\n"
         "问题：今天天气怎么样\n"
         "输出：无"),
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

def get_last_human_message(messages):
    """取最近一条用户消息（条件边在主节点之后执行，最后一条通常是 AI 回复）"""
    return next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)


def node_main1(state: MainState) -> MainState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个智能助手。问天气调用get_weather工具，问作业转科目识别节点，其他问题直接回答。"),
        MessagesPlaceholder(variable_name="messages")
    ])
    response = model_with_tools.invoke(prompt.format_messages(messages=state["messages"]))
    if response.tool_calls:
        print(f"[主图] 模型决定调用工具: {[tc['name'] for tc in response.tool_calls]}", flush=True)
        # 工具调用后还会回到主节点，本轮科目识别留到下一轮完成
        return {"messages": [response]}

    # 用模型识别用户问题涉及的科目，而不是按字面关键词匹配
    subjects = []
    if not state.get("subject_done"):
        last_human = get_last_human_message(state["messages"])
        if last_human:
            subjects = node_identify_subjects_logic(last_human.content)
            print(f"[主图] 模型识别科目: {subjects}", flush=True)
    return {"messages": [response], "identified_subjects": subjects}

def node_main2(state: MainState) -> MainState:
    """执行工具调用，结果写回消息后返回主图，由主节点生成最终回复"""
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None)
    if not tool_calls:
        return {"messages": [], "results": ["无法获取天气信息"]}

    tool_messages = []
    contents = []
    for tool_call in tool_calls:
        print(f"[工具调用] {tool_call['name']}，参数: {tool_call['args']}", flush=True)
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
    last_human = get_last_human_message(state["messages"])
    user_question = last_human.content if last_human else ""
    subjects = state.get("identified_subjects", [])
    subject_state = {
        "subject": "",
        "question": user_question,
        "answers": [],
        "identified_subjects": subjects
    }
    print(f"[主图] 进入科目子图，问题: {user_question}，科目: {subjects}", flush=True)
    # 子图自带 checkpointer，手动调用时 config 不会自动透传，必须显式传 thread_id
    main_thread_id = config.get("configurable", {}).get("thread_id", "default")
    sub_thread_id = f"{main_thread_id}:subject"
    # 子图按当前问题独立运行，先清掉上一轮检查点，避免 answers 累积
    compiled_subject_graph.checkpointer.delete_thread(sub_thread_id)
    sub_config = {"configurable": {"thread_id": sub_thread_id}}
    result = compiled_subject_graph.invoke(subject_state, config=sub_config)
    answers = result.get("answers", [])
    answer = "\n\n".join(answers)
    print(f"[主图] 科目子图返回，回答数: {len(answers)}", flush=True)
    return {"messages": [AIMessage(content=answer)], "results": answers, "subject_done": True}


def main_condition_edge(state: MainState) -> str:
    """主图条件边：工具调用走 node_main2，有识别科目走 node_subject，其余结束"""
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "node_main2"
    # 路由依据是 node_main1 用模型识别的科目；subject_done 防止结果回灌后再次进入
    if not state.get("subject_done") and state.get("identified_subjects"):
        return "node_subject"
    return END

def main_graph_mode():
    main_checkpointer = create_checkpointer(MYSQL_CONN_MAIN)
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

    # 进入科目子图或执行工具调用之前暂停，给用户一次重写主图回复的机会
    return main_graph.compile(
        checkpointer=main_checkpointer,
        interrupt_before=["node_subject", "node_main2"],
    )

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
    print("  - 科目子图记忆: langgraph_subject 数据库")
    print("  - 进入科目子图/调用工具前会暂停，可输入内容重写主图回复")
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
                {"messages": [HumanMessage(content=user_input)], "city": "北京", "results": [], "identified_subjects": [], "subject_done": False},
                config=config
            )
            # 断点：图停在 node_subject / node_main2 之前，先让用户检查并重写主图回复
            snapshot = app.get_state(config)
            if snapshot.next:
                draft = result["messages"][-1]
                where = "科目子图" if "node_subject" in snapshot.next else "工具调用"
                print(f"\n助手(草稿，即将进入{where}): {draft.content or '(无文字内容)'}")
                new_text = input("回车直接继续，输入新内容则重写这条回复: ").strip()
                if new_text:
                    # 保留 tool_calls，只改文字，不影响原本的路由意图
                    rewritten = AIMessage(content=new_text, tool_calls=getattr(draft, "tool_calls", None) or [])
                    app.update_state(config, {"messages": [RemoveMessage(id=draft.id), rewritten]})
                    print("[重写] 主图回复已替换，继续执行...", flush=True)
                result = app.invoke(None, config=config)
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


    