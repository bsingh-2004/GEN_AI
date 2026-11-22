from langgraph.graph import START , END , StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt , Command

from state import BlogState
from agents import get_llm , researcher_agent , writer_agent , editor_agent
from typing import Literal

max_revision=3

## defining the nodes
def researcher_node(state:BlogState):
    """researcher agent generates (or revises) the research outline"""
    llm=get_llm()

    research_data=researcher_agent(
        llm=llm,
        topic=state.topic,
        audience=state.audience,
        feedback=state.research_feedback

    )
    state.research=research_data
    state.research_feedback= ""

    return state

def human_review_research_node(state:BlogState):
    """pause and ask the human to approve the research or send the feedback"""
    decision =interrupt({
        "stage":"researcher_review",
        "research": state.research,
        "instructions":(
            "reply with approve to continue to writting",
            "or describe what to change to send it back to the researcher"
        )
    })
    if isinstance(decision,dict):
        action=decision.get("action","approve")
        feedback=decision.get("feedback" ,"")
    else:
        text=str(decision)
        action="approve" if text.lower() in ["approve","appreoved","ok"," yes","process",""] else "revise"
        feedback = "" if action =="approve" else text

    state.research_feedback=feedback
    return state



def writer_node(state:BlogState):
    """writter agent produce the full draft blog (or revive it)"""
    llm=get_llm()

    draft_data=writer_agent(
        llm=llm,
        topic=state.topic,
        audience=state.audience,
        feedback=state.draft_feedback,
        research=state.research
    )
    state.draft=draft_data
    state.draft_feedback= ""

    return state

def human_review_draft_node(state:BlogState):
    """pause and ask the human to approve the draft or send the feedback"""
    decision =interrupt({
        "stage":"draft_review",
        "research": state.draft,
        "instructions":(
            "reply with approve to continue to send the editor",
            "or describe what to change to send it back to the writer"
        )
    })
    if isinstance(decision,dict):
        action=decision.get("action","approve")
        feedback=decision.get("feedback" ,"")
    else:
        text=str(decision)
        action="approve" if text.lower() in ["approve","appreoved","ok"," yes","process",""] else "revise"
        feedback = "" if action =="approve" else text

    state.draft_feedback=feedback
    return state



def editor_node(state:BlogState):
    llm=get_llm()
    final=editor_agent(
        llm=llm,
        topic=state.topic,
        draft=state.draft
    )
    state.final_blog=final
    return state

## conditional edges

def route_after_research_review(state:BlogState) -> Literal["research","writer"]:
    if state.research_feedback:
        return "research"
    else:
        return "writer"




def route_after_draft_review(state:BlogState) -> Literal["edit","writer"]:
    if state.draft_feedback and state.revision_count < max_revision:
        return "writer"
    else:
        return "edit"


## build and compile the graph
def build_blog_graph():
    builder=StateGraph(BlogState)

    ##add  nodes 
    builder.add_node("research",researcher_node)
    builder.add_node("review_research",human_review_research_node)
    builder.add_node("writer",writer_node)
    builder.add_node("review_draft",human_review_draft_node)
    builder.add_node("edit",editor_node)




    ## add edge
    builder.add_edge(START,"research")
    builder.add_edge("research","review_research")
    builder.add_conditional_edges("review_research",route_after_research_review,{"research":"research" , "writer":"writer"})
    builder.add_edge("writer","review_draft")
    builder.add_conditional_edges("review_draft",route_after_draft_review,{"writer":"writer" , "edit":"edit"})
    builder.add_edge("edit",END)


    graph=builder.compile(checkpointer=InMemorySaver())

    return graph






    