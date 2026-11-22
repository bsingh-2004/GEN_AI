from pydantic import BaseModel

class BlogState(BaseModel):
    ## user input
    topic : str =""
    audience : str ="general reader"

    ## researcher output
    research : str =""
    research_feedback :str =""


    ## writer output
    draft : str =""
    draft_feedback : str =""


    ## editor output
    final_blog : str ="" 


    ## metadata
    revision_count : int =0