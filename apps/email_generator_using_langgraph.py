"""
graph.py
Flow: email_generator -> human_reviewing_email -> sending_email
(if the human asks for changes, it goes back to email_generator)
"""
import os
import uuid
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from email.mime.text import MIMEText
 
from dotenv import load_dotenv
 
load_dotenv()

from langgraph.types import Command
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field
import streamlit as st
 
 

# 1. STATE  (the data that moves between the nodes)

class EmailState(BaseModel):
    # ---- user input ----
    topic: str = Field(description="topic the email should be written on")
    receivers_email: str = Field(description="email address we want to send to")
    tone: str = "professional"
 
    #  written by the LLM 
    subject: str = ""
    body: str = ""

    attachments: list[dict] = []   # each file is {"name": ..., "data": bytes}

 
    #  written at human review 
    draft_feedback: str = ""   # what the user wants changed
    decision: str = ""         # "approve" | "revise" | "cancel"
 
    #  final result 
    status: str = ""
 
 
# What we want the LLM to give back (subject + body)
class EmailContent(BaseModel):
    subject: str = Field(description="Short, specific subject line")
    body: str = Field(description="Complete plain-text email body with greeting and sign-off")
 
 

# 2. LLM
llm =ChatGroq(model="openai/gpt-oss-20b")
structured_llm = llm.with_structured_output(EmailContent)
 
 
# 3. PROMPTS (ChatPromptTemplate)
GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert email writer who writes clear, polite and effective emails.
 
Follow these rules strictly:
1. SUBJECT: maximum 8 words, specific to the topic, no ALL CAPS, no clickbait.
2. BODY structure:
   - Greeting line.
   - First sentence states the purpose of the email.
   - One or two short paragraphs with the important details.
   - A clear closing line or call to action (what should the reader do next?).
   - Sign-off with the sender name.
3. TONE: {tone}.
4. LENGTH: 80 to 150 words unless the topic really needs more.
5. NEVER invent facts, dates, numbers, names, links or attachments that are not in the topic.
   If a detail is missing, write the sentence so it does not need that detail.
6. GREETING: use the receiver's name only if it is obvious from the email address, otherwise write "Hi,".
7. Plain text only. No markdown, no placeholders like [Name] or [Date].""",
        ),
        (
            "human",
            "Receiver email: {receiver}\nSender name: {sender}\nTopic: {topic}",
        ),
    ]
)
 
REVISE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert email editor.
You will get an existing email draft and feedback from the sender.
 
Rules:
1. Apply the feedback exactly.
2. Keep everything the feedback does not mention (facts, structure, sign-off).
3. TONE: {tone}.
4. NEVER invent facts, dates, numbers, names, links or attachments.
5. Plain text only. No markdown, no placeholders like [Name] or [Date].
Return the full updated subject and body.""",
        ),
        (
            "human",
            "Sender name: {sender}\n\nCurrent subject: {subject}\n\nCurrent body:\n{body}\n\nFeedback: {feedback}",
        ),
    ]
)
# 4. HELPER FUNCTION (used by the sending node)
def send_email(receiver_email: str, subject: str, body: str) -> None:
    sender_email = os.getenv("GMAIL_email")
    app_password = os.getenv("GMAIL_password")  # use the same name as in your .env
 
    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = receiver_email
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))

     # add every uploaded file to the email

    for file in attachments:
        part = MIMEApplication(file["data"], Name=file["name"])
        part["Content-Disposition"] = f'attachment; filename="{file["name"]}"'
        message.attach(part)

 
    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(sender_email, app_password)
        server.sendmail(sender_email, receiver_email, message.as_string())
 
# 5. NODES
def email_generator(state: EmailState) -> dict:
    """LLM writes the subject and body (or rewrites it using feedback)."""
    sender = os.getenv("SENDER_NAME", "Badal")
 
    if state.draft_feedback:
        # the user gave feedback -> revise the existing draft
        chain = REVISE_PROMPT | structured_llm
        result = chain.invoke(
            {
                "tone": state.tone,
                "sender": sender,
                "subject": state.subject,
                "body": state.body,
                "feedback": state.draft_feedback,
            }
        )
    else:
        # first time -> write a fresh email
        chain = GENERATE_PROMPT | structured_llm
        result = chain.invoke(
            {
                "tone": state.tone,
                "sender": sender,
                "receiver": state.receivers_email,
                "topic": state.topic,
            }
        )
 
    return {"subject": result.subject, "body": result.body}
 
 
def human_reviewing_email(state: EmailState) -> dict:
    """Node 2: pause the graph and wait for the user (approve / revise / cancel)."""
    answer = interrupt(
        {
            "to": state.receivers_email,
            "subject": state.subject,
            "body": state.body,
        }
    )
    # `answer` is whatever we pass in Command(resume=...) from Streamlit
    update = {
        "decision": answer["decision"],
        "draft_feedback": answer.get("feedback", ""),
    }
    if answer["decision"] == "cancel":
        update["status"] = "Cancelled. Email was not sent."
    return update
 
 
def sending_email(state: EmailState) -> dict:
    """Node 3: send the approved email."""
    try:
        send_email(state.receivers_email, state.subject, state.body)
        return {"status": f"Email sent successfully to {state.receivers_email}"}
    except Exception as e:
        return {"status": f"Failed to send email: {e}"}
 
 
# 6. ROUTER (decides which node runs after human review)
def route_after_review(state: EmailState) -> str:
    if state.decision == "approve":
        return "sending_email"
    if state.decision == "revise":
        return "email_generator"
    return END
 
 

# 7. BUILD THE GRAPH
builder = StateGraph(EmailState)
 
builder.add_node("email_generator", email_generator)
builder.add_node("human_reviewing_email", human_reviewing_email)
builder.add_node("sending_email", sending_email)
 
builder.add_edge(START, "email_generator")
builder.add_edge("email_generator", "human_reviewing_email")
builder.add_conditional_edges(
    "human_reviewing_email",
    route_after_review,
    ["sending_email", "email_generator", END],
)
builder.add_edge("sending_email", END)
 
# MemorySaver is needed so the graph can pause (interrupt) and continue later
@st.cache_resource
def build_graph():
    return builder.compile(checkpointer=MemorySaver())

graph = build_graph()
 

 
## streamlit UI
 
st.title("AI Email Writer")
st.write("Generate an email using your AI agents.")  ## these are headings for UI interface
 
receiver = st.text_input("Receiver's Email")  ## takes receiver email from user
topic = st.text_input("Enter Email Topic")  ## takes topic from user
attachments: list[dict] = []   # each file is {"name": ..., "data": bytes}

 
if st.button("Generate Email"):  ## when user clicks the generate email button
    if not receiver.strip() or not topic.strip():
        st.warning("Please enter the receiver's email and the topic.")  ## appears if anything is empty
    else:
        # new thread_id for every new email, so old feedback never leaks into a new email
        st.session_state.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
 
        result = graph.invoke(
            {"topic": topic, "receivers_email": receiver},  ## initial values of EmailState
            config=st.session_state.config,
        )
        st.session_state.result = result  ## streamlit reruns everything, so store the result in session state
 
# Human approval
 
if "result" in st.session_state:  ## when there is some result stored inside session_state
    result = st.session_state.result
 
    if result.get("__interrupt__"):  ## graph is paused at human_reviewing_email
        review = result["__interrupt__"][0].value  ## the draft we sent from the node
 
        st.subheader("Review Email Draft")
        st.write("**To:**", review["to"])
        st.write("**Subject:**", review["subject"])
        st.text(review["body"])
 
        feedback = st.text_input("What should be changed?")  ## takes feedback from user
 
        if st.button("Approve"):  ## when user clicks approve, resume the paused graph
            result = graph.invoke(
                Command(resume={"decision": "approve", "feedback": ""}),
                config=st.session_state.config,
            )
            st.session_state.result = result
            st.rerun()  ## rerun to show the latest result on UI
 
        if st.button("Request Changes"):
            if feedback.strip():
                result = graph.invoke(
                    Command(resume={"decision": "revise", "feedback": feedback}),
                    config=st.session_state.config,
                )
                st.session_state.result = result
                st.rerun()
            else:
                st.warning("Please enter your feedback.")  ## if no feedback was given
 
    elif result.get("status"):  ## no interrupt -> graph finished (sent / failed)
        st.subheader("Result")
        st.write(result["status"])
 
