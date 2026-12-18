# TaskBot: Text-to-SQL Data Analyst Agent

Ask questions about tasks, projects and users in plain English. TaskBot writes the
MySQL query, runs it, and explains the result. Any change to the data needs your approval.

## Features
- Plain English to SQL, including JOINs and GROUP BY across 3 related tables
- "SQL used" box under every answer, so you can verify the query
- Human-in-the-loop: INSERT / UPDATE / DELETE are only staged, and run after you click Approve
- The agent can create new projects (INSERT only, with approval), but cannot update or delete them
- Layered safety: least-privilege MySQL user, SELECT-only read tool, query validator
  (one statement, no comments, WHERE required for UPDATE/DELETE)
- Sidebar dashboard with live charts and per-session conversation memory

## Tech stack
Python, LangChain, LangGraph, Groq (gpt-oss-20b), MySQL, SQLAlchemy, Streamlit

## How it works
Question -> LLM (schema in prompt) -> run_select / propose_change tool -> safety check -> MySQL.
Staged changes wait in the UI for Approve or Reject.

## Setup
1. Install MySQL and Python 3.10+
2. `pip install -r requirements.txt`
3. Edit the password in `schema.sql`, then run it in MySQL Workbench
   (or `mysql -u root -p < schema.sql`)
4. Create a `.env` file (see `.env.example`) with your Groq API key and the DB URL.
   If your password has special characters, URL-encode them (for example `@` becomes `%40`)
5. `streamlit run mysql_agent.py`

## Example questions
- How many tasks are there in each status?
- Show all overdue tasks with the assigned person
- Which project has the most pending tasks?
- Add a task 'Volleyball' to the Playing Games project
- Mark task 7 as completed

## Limitations
In-memory chat history, sample data, no user login. The LLM can still guess wrong,
which is why every data change needs approval.