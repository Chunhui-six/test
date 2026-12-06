"""
LangGraph + MySQL Text-to-SQL Agent。
按参考图补齐 7 个业务节点：意图 -> Schema -> 生成 -> 校验 -> 执行 -> 结果校验 -> 回答。
"""

import os
import re
import sys
from typing import TypedDict

import sqlglot
from langchain_community.utilities import SQLDatabase
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from sqlglot import exp

DB_URI = "mysql+pymysql://root:da123456@192.168.1.105:13307/test_dify"

llm = ChatOpenAI(
    model_name="qwen3.6-flash",
    api_key=os.getenv("QWEN_API_KEY", "not-set"),
    base_url="https://llm-0vksjtr7rk6p888v.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False},
)


class State(TypedDict):
    question: str
    intent: str          # QUERY / CHAT / DENY
    schema: str
    sql: str
    error: str
    result: str
    tries: int
    answer: str


_db = None


def get_db() -> SQLDatabase:
    """延迟连接，保证 --graph 不需要数据库。"""
    global _db
    if _db is None:
        _db = SQLDatabase.from_uri(DB_URI)
    return _db


def ask(system: str, human: str) -> str:
    return llm.invoke(
        [SystemMessage(content=system), HumanMessage(content=human)]
    ).content


def check_intent(state: State) -> dict:
    text = ask(
        "你是 SQL 查询助手的前置检查器。只输出一个词：\n"
        "QUERY=需要查询数据库；CHAT=普通聊天；DENY=要求增删改或绕过权限。",
        state["question"],
    ).upper()
    match = re.search(r"\b(QUERY|CHAT|DENY)\b", text)
    return {"intent": match.group(1) if match else "QUERY"}


def get_schema(state: State) -> dict:
    database = get_db()
    tables = database.get_usable_table_names()
    return {"schema": database.get_table_info(tables)}


def generate_sql(state: State) -> dict:
    prompt = f"""你是 MySQL 专家。根据表结构把用户问题转换成一条 SELECT。

表结构：
{state['schema']}

要求：
1. 只输出 SQL，不要解释，不要 Markdown。
2. 只能 SELECT，最多 10 行。
3. 字符串用单引号，不要臆造字段。

用户问题：{state['question']}
"""
    if state["error"]:
        prompt += f"\n上次错误：{state['error']}\n请修正。"

    text = ask("你只负责生成 SQL。", prompt)
    text = re.sub(r"```sql|```", "", text, flags=re.I).strip()
    match = re.search(r"(?is)\b(select|with)\b", text)
    sql = text[match.start():].rstrip(";").strip() if match else text

    return {
        "sql": sql,
        "error": "",
        "result": "",
        "tries": state["tries"] + 1,
    }


def validate_sql(state: State) -> dict:
    """多层校验的简化版：sqlglot 解析 + 只允许单条 SELECT + 自动 LIMIT。"""
    try:
        statements = sqlglot.parse(state["sql"], read="mysql")
    except Exception as exc:
        return {"error": f"SQL 语法错误：{exc}"}

    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        return {"error": "只允许单条 SELECT 查询"}

    query = statements[0]
    if query.args.get("limit") is None:
        query = query.limit(10)
    return {"sql": query.sql(dialect="mysql"), "error": ""}


def execute_sql(state: State) -> dict:
    try:
        database = get_db()
        database.run("EXPLAIN " + state["sql"])
        return {"result": database.run(state["sql"]), "error": ""}
    except Exception as exc:
        return {"error": str(exc)}


def check_result(state: State) -> dict:
    if state["error"]:
        return {}
    if not (state["result"] or "").strip():
        return {"error": "查询结果为空"}
    return {}


def route_after_intent(state: State) -> str:
    return "schema" if state["intent"] == "QUERY" else "answer"


def route_after_validate(state: State) -> str:
    if not state["error"]:
        return "execute"
    if state["tries"] < 3:
        return "generate"
    return "answer"


def route_after_check(state: State) -> str:
    if not state["error"]:
        return "answer"
    if state["tries"] < 3:
        return "generate"
    return "answer"


def answer(state: State) -> dict:
    if state["intent"] == "DENY":
        return {"answer": "抱歉，这个工具只允许只读查询。"}
    if state["intent"] == "CHAT":
        return {"answer": ask("你是助手，请简短回答。", state["question"])}

    if state["error"]:
        if "查询结果为空" in state["error"]:
            return {"answer": "没有查到符合条件的数据。"}
        return {"answer": f"查询失败：{state['error']}"}

    text = ask(
        "根据查询结果用中文简洁回答，不要编造数据。",
        f"问题：{state['question']}\nSQL：{state['sql']}\n结果：{state['result']}",
    )
    return {"answer": text}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("intent", check_intent)
    graph.add_node("schema", get_schema)
    graph.add_node("generate", generate_sql)
    graph.add_node("validate", validate_sql)
    graph.add_node("execute", execute_sql)
    graph.add_node("check_result", check_result)
    graph.add_node("answer", answer)

    # schema 会通过 state 传给 validate；这里不额外加 schema->validate，
    # 否则 validate 会在 SQL 还没生成时先执行一次。
    graph.add_edge(START, "intent")
    graph.add_conditional_edges(
        "intent", route_after_intent, {"schema": "schema", "answer": "answer"}
    )
    graph.add_edge("schema", "generate")
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"execute": "execute", "generate": "generate", "answer": "answer"},
    )
    graph.add_edge("execute", "check_result")
    graph.add_conditional_edges(
        "check_result",
        route_after_check,
        {"generate": "generate", "answer": "answer"},
    )
    graph.add_edge("answer", END)
    return graph.compile()


def agent_loop(question: str, app) -> State:
    return app.invoke(
        {
            "question": question,
            "intent": "",
            "schema": "",
            "sql": "",
            "error": "",
            "result": "",
            "tries": 0,
            "answer": "",
        }
    )


if __name__ == "__main__":
    app = build_graph()

    if "--graph" in sys.argv:
        print(app.get_graph().draw_mermaid())
        raise SystemExit

    if not os.getenv("QWEN_API_KEY"):
        raise SystemExit("请先设置环境变量 QWEN_API_KEY")

    question = " ".join(arg for arg in sys.argv[1:] if arg != "--graph").strip()
    if not question:
        question = input("问题：").strip()

    result = agent_loop(question, app)
    print(f"\nSQL：{result['sql'] or '（未生成）'}")
    print(f"助手：{result['answer']}")
