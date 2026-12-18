"""
TaskBot: Text-to-SQL Data Analyst (single file)
Run with:  streamlit run app.py

How it works:
1. You ask a question in English.
2. The LLM writes a SQL query using two tools:
     run_select      -> reads data (runs immediately)
     propose_change  -> only PREPARES an INSERT/UPDATE/DELETE
3. Prepared changes show up with Approve / Reject buttons.
   Nothing changes in the database until you click Approve.
"""

import os
import re
import uuid

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from langchain_community.utilities import SQLDatabase
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# This must be the first Streamlit command
st.set_page_config(page_title="TaskBot", page_icon="🗂️")

# ============================================================
# 1. DATABASE CONNECTION
# ============================================================
load_dotenv()  # reads GROQ_API_KEY and DB_URL from the .env file
DB_URL = os.getenv("DB_URL")
if not DB_URL:
    st.error("DB_URL is missing. Copy .env.example to .env and fill it in.")
    st.stop()

engine = create_engine(DB_URL, pool_pre_ping=True)

# SQLDatabase is only used to get the table structure for the prompt
db = SQLDatabase(engine, include_tables=["users", "projects", "tasks"],
                 sample_rows_in_table_info=0)


# ============================================================
# 2. SAFETY CHECK (runs before any SQL touches the database)
# ============================================================
BLOCKED_WORDS = {"insert", "update", "delete", "drop", "alter", "truncate",
                 "create", "grant", "revoke", "replace", "into", "call"}


def check_sql(query, kind):
    """kind is 'select' or 'change'. Returns an error message, or None if the query is OK."""
    q = query.strip().rstrip(";").strip().lower()
    # Hide the text inside quotes, so a task title like 'Update resume' is not
    # mistaken for the SQL command UPDATE
    q = re.sub(r"'[^']*'|\"[^\"]*\"", "''", q)

    if ";" in q:
        return "Rejected: only one SQL statement is allowed."
    if "--" in q or "/*" in q:
        return "Rejected: SQL comments are not allowed."

    if kind == "select":
        if not q.startswith("select"):
            return "Rejected: only SELECT queries are allowed here."
        if set(re.findall(r"[a-z_]+", q)) & BLOCKED_WORDS:
            return "Rejected: the query contains a blocked keyword."
    else:
        if not re.match(r"(insert|update|delete)\b", q):
            return "Rejected: only INSERT, UPDATE or DELETE are allowed."
        if not re.search(r"\btasks\b", q):
            return "Rejected: changes are only allowed on the tasks table."
        if not q.startswith("insert") and not re.search(r"\bwhere\b", q):
            return "Rejected: UPDATE and DELETE must have a WHERE clause."
    return None


def to_sql(query):
    """Clean the query and make it safe for SQLAlchemy's text()."""
    q = query.strip().rstrip(";").strip()
    return text(q.replace(":", "\\:"))  # a colon would otherwise look like a parameter


# ============================================================
# 3. TOOLS (the only things the LLM is allowed to do)
# ============================================================
@tool
def run_select(query: str) -> str:
    """Run a read-only MySQL SELECT query and return the rows.
    Use this to answer questions and to look up ids before a change."""
    error = check_sql(query, "select")
    if error:
        return error
    if not re.search(r"\blimit\b", query.lower()):
        query = query.strip().rstrip(";") + " LIMIT 50"  # never return huge results
    try:
        with engine.connect() as conn:
            result = conn.execute(to_sql(query))
            rows = result.fetchall()
            return f"columns: {list(result.keys())}\nrows: {rows}"
    except Exception as e:
        return f"SQL error: {e}"


@tool
def propose_change(query: str) -> str:
    """Prepare an INSERT, UPDATE or DELETE on the tasks table.
    This does NOT run it. The user must click Approve in the app first."""
    error = check_sql(query, "change")
    if error:
        return error
    return "Change prepared. It will only run after the user clicks Approve."


# ============================================================
# 4. THE AGENT
# ============================================================
SYSTEM_PROMPT = (
    """You are TaskBot, a data analyst assistant for a MySQL database.
You answer questions about tasks, projects and users by writing SQL.

TOOLS:
- run_select(query): reads data. Runs immediately.
- propose_change(query): prepares an INSERT, UPDATE or DELETE on the tasks table.
  It does NOT run. The user must approve it in the app.

RULES:
1. Use only the tables and columns in the schema below. Never guess names.
2. Use MySQL syntax. "Overdue" means due_date < CURDATE() and status != 'completed'.
3. Use JOINs to show names (project name, user name) instead of raw ids.
4. Add LIMIT 20 unless the user asks for all rows.
5. You can only change the tasks table. UPDATE and DELETE need a WHERE clause.
   First run a SELECT to find the exact row id, then filter by that id.
   For INSERT, look up project_id and assigned_to with a SELECT first.
6. After propose_change, say what you prepared and ask the user to click Approve.
   Never say the change is already done.
7. If asked to DROP or ALTER, or to change users/projects, politely say you cannot.
8. If the request is unclear (for example two similar task titles), ask a short question.
9. Show lists as a markdown table. Keep answers short.
10. If a query gives an error, fix it and try once more.
11. Never assume which projects or users exist. Always look them up with a SELECT
    first, using LIKE '%name%'. If the lookup returns no rows, say it was not found.
DATABASE SCHEMA:
"""
    + db.get_table_info()
)


@st.cache_resource  # build the agent only once, not on every Streamlit rerun
def get_agent():
    model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    return create_agent(
        model=model,
        tools=[run_select, propose_change],
        checkpointer=InMemorySaver(),  # remembers the chat, per thread_id
        system_prompt=SYSTEM_PROMPT,
    )


agent = get_agent()


def ask(question, thread_id):
    """Send a question to the agent.
    Returns: answer text, SELECT queries used, changes waiting for approval."""
    response = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"configurable": {"thread_id": thread_id}},
    )
    messages = response["messages"]
    answer = messages[-1].content
    if not isinstance(answer, str):
        answer = str(answer)

    # Look only at this turn: everything after the last user message
    last_user = max(i for i, m in enumerate(messages) if m.type == "human")
    selects, changes = [], []
    for m in messages[last_user:]:
        for call in getattr(m, "tool_calls", None) or []:
            query = call["args"].get("query")
            if not query:
                continue
            if call["name"] == "run_select":
                selects.append(query)
            elif call["name"] == "propose_change" and check_sql(query, "change") is None:
                changes.append(query)
    return answer, selects, list(dict.fromkeys(changes))  # dict.fromkeys removes duplicates


def run_change(query):
    """Run an approved change. Returns how many rows were affected."""
    error = check_sql(query, "change")  # check again, just to be safe
    if error:
        raise ValueError(error)
    with engine.begin() as conn:  # begin() saves (commits) automatically on success
        return conn.execute(to_sql(query)).rowcount


# ============================================================
# 5. STREAMLIT UI
# ============================================================
st.title("TaskBot: Text-to-SQL Data Analyst")
st.caption("Ask questions about tasks, projects and users in plain English.")

# Streamlit reruns this whole file on every click, so we keep data in session_state
if "history" not in st.session_state:
    st.session_state.history = []   # chat messages shown on screen
if "pending" not in st.session_state:
    st.session_state.pending = []   # changes waiting for Approve / Reject
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())  # separate memory for each visitor


def show_sql(queries):
    """Show the SQL in a collapsible box, so the user can verify it."""
    if queries:
        with st.expander("SQL used"):
            for q in queries:
                st.code(q, language="sql")


def finish_change(change_id, approved):
    """Runs when the user clicks Approve or Reject."""
    item = next((c for c in st.session_state.pending if c["id"] == change_id), None)
    if item is None:
        return
    if approved:
        try:
            rows = run_change(item["sql"])
            note = f"Approved and executed. {rows} row(s) changed."
        except Exception as e:
            note = f"Could not run the change: {e}"
    else:
        note = "Change rejected. Nothing was modified."
    st.session_state.pending = [c for c in st.session_state.pending if c["id"] != change_id]
    st.session_state.history.append({"role": "assistant", "content": note})


# ---------- Sidebar: charts and example questions ----------
with st.sidebar:
    st.header("Dashboard")
    try:
        st.subheader("Tasks by status")
        df = pd.read_sql(text("SELECT status, COUNT(*) AS tasks FROM tasks GROUP BY status"), engine)
        st.bar_chart(df.set_index("status"))

        st.subheader("Tasks by project")
        df = pd.read_sql(text(
            "SELECT p.name AS project, COUNT(t.id) AS tasks "
            "FROM projects p LEFT JOIN tasks t ON t.project_id = p.id "
            "GROUP BY p.name"), engine)
        st.bar_chart(df.set_index("project"))
    except Exception as e:
        st.warning(f"Could not load charts: {e}")

    st.subheader("Try asking")
    st.markdown(
        "- Show my overdue tasks\n"
        "- Which project has the most pending tasks?\n"
        "- How many high priority tasks does each person have?\n"
        "- Add a task 'Prepare for interview' to Interview Prep, high priority\n"
        "- Mark the task 'Revise SQL joins' as completed"
    )

# ---------- Show earlier messages ----------
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sql(msg.get("sql"))

# ---------- Handle a new question ----------
prompt = st.chat_input("Ask a question or request a change...")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.history.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, selects, changes = ask(prompt, st.session_state.thread_id)
            except Exception as e:
                answer, selects, changes = f"Something went wrong: {e}", [], []
        st.markdown(answer)
        show_sql(selects)

    st.session_state.history.append({"role": "assistant", "content": answer, "sql": selects})
    for sql in changes:
        st.session_state.pending.append({"id": str(uuid.uuid4()), "sql": sql})

# ---------- Approval boxes for prepared changes ----------
for change in st.session_state.pending:
    with st.container(border=True):
        st.warning("TaskBot wants to change the database. Review the SQL:")
        st.code(change["sql"], language="sql")
        col1, col2 = st.columns(2)
        col1.button("Approve", key=f"ok_{change['id']}",
                    on_click=finish_change, args=(change["id"], True))
        col2.button("Reject", key=f"no_{change['id']}",
                    on_click=finish_change, args=(change["id"], False))