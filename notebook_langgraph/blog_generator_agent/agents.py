import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


## defining methods

## get llm
def get_llm(model_name : str ="openai/gpt-oss-20b",temperature : float =0.5):
    api_key=os.getenv("GROQ_API_KEY")
    llm=ChatGroq(model=model_name,temperature=temperature,api_key=api_key)
    return llm

## research agent

researcher_prompt=ChatPromptTemplate.from_messages([
    {"role":"system","content":"""
      "you are a research agent . given a blog topic and target audience , produce a clear,"
      "structured research outline . include :\n"
      "1. 5 -7 key points the blog should cover\n"
      "2. important facts , stats , or examples for each points\n"
      "3. suggested angle or hook\n"
      "be concise . use bullet points . do not write the full blog yet ."
      """},
    {"role":"user","content":"topic :{topic},audience:{audience},{revision_hints},write the research outline now"}
])

def researcher_agent(llm : ChatGroq, topic : str, audience : str, feedback : str="") -> str:
    revision_hints=f"the human provided this feedback on your previous research - please address it :{feedback}."
    if not feedback:
        revision_hints="this is your first attempt ."

    chain=researcher_prompt | llm

    result=chain.invoke({
        "topic":topic,
        "audience":audience,
        "revision_hints":revision_hints
    })
    return result.content


## writer agent
writer_prompt=ChatPromptTemplate.from_messages([
    {"role":"system","content":"""
      "you are a blog writer agent . using the research notes provided , write a complete ,"
      "engaging blog post .\n"
      "rules :\n"
      "length : 500 -800 words \n"
      "structure : catchy title , intro hook , 3-5 sections with h2 heading , conclusion\n"
      "tone : clear , friendly , suited to the target audience\n"
      "use markdown formattting\n"
      " do not add a 'word count' line at the end"
      """},
    {"role":"user","content":"""
          topic : {topic},
          audience :{audience},
          research notes : {research},

          {revision_hints}

          write a full blog post now .
        
     """}
])


def writer_agent(llm : ChatGroq, topic : str, audience : str, feedback : str="", research : str="") -> str:
    revision_hints=f"the human provided this feedback on your previous draft and asked for these changes:{feedback}. please apply these changes during writing the blog "
    if not feedback:
        revision_hints="this is your first attempt ."

    chain=writer_prompt | llm

    result=chain.invoke({
        "topic":topic,
        "audience":audience,
        "revision_hints":revision_hints,
        "research":research
    })
    return result.content



## editor agent
editor_prompt=ChatPromptTemplate.from_messages([
    {"role":"system","content":"""
      "you are a editor agent - the final quality gate before publishing.\n"
      "take the draft and produce the final polished version . specifically :\n"
      "- fir grammer , spelling , and awkward phrasing\n"
      "-tighten wordy sentences\n"
      "- improve flow and transition between sections\n"
      "- make the title and intro more compelling if needed\n"
      "- keep The same structure and markdown formatting\n"
      "blog wording should look like human , not AI , and don't use special chars and complex / fency word\n"
      "output only the final published blog post - no commentry."
      
      """},
    {"role":"user","content":"""
          topic : {topic},
          audience :{audience},
          draft : {draft}

          return the published blog post.
        
     """}
])

def editor_agent(llm : ChatGroq, topic : str, draft:str="") -> str:
    

    chain=editor_prompt | llm

    result=chain.invoke({
        "topic":topic,
        "draft" : draft
        

    })
    return result.content