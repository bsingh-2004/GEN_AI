
from dotenv import load_dotenv
 
load_dotenv()
 
import os
import re
 
import streamlit as st
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from sentence_transformers import CrossEncoder
 
# SETTINGS  (you can change these numbers to experiment)
BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))  # the "apps" folder
PDF_FOLDER = os.path.join(BASE_FOLDER, "docs_files")      # PDFs are saved here
DB_FOLDER = os.path.join(BASE_FOLDER, "chroma_db")        # ChromaDB saves data here
COLLECTION_NAME = "pdf_docs"
 
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
 
SEARCH_K = 10     # each search first brings back 10 chunks
FINAL_K = 4       # reranker keeps the best 4
MIN_SCORE = -3.0  # reranker score lower than this = "not relevant" (tune later)
 
# Questions for the accuracy test. The 3 below are only EXAMPLES.
# Replace them with 20-30 questions from YOUR PDFs.
#   question = what a user would ask
#   keyword  = a short exact word/number from the PDF that must be in the right chunk

## we can change the test set according to the pdfs we are using .
TEST_SET = [
    {"question": "What was the first short story Ruskin Bond wrote?", "keyword": "Untouchable"},  # page 2
    {"question": "Which prize did Ruskin Bond's first novel win?", "keyword": "John Llewellyn Rhys"},  # page 3
    {"question": "In which street was little Ali's kite caught in a banyan tree?", "keyword": "Gali Ram Nath"},  # page 215
    {"question": "Which house names are listed besides The Oaks, The Parsonage and The Pines?", "keyword": "Dumbarnie"},  # page 219
    {"question": "Where did the river around the small island finally end?", "keyword": "Bay of Bengal"},  # page 225
    {"question": "Who lives in the villages on the fringe of the forest on the left bank of the Ganga?", "keyword": "bamboo cutters"},  # page 268
    {"question": "What was Grandmother knitting for the narrator's father?", "keyword": "pullover"},  # page 323
    {"question": "What did Life magazine call the school in Simla?", "keyword": "Eton of the East"},  # page 338
    {"question": "Who is the born murderer who used poison?", "keyword": "William Jones"},  # page 348
    {"question": "Which tree had barely come into flower when the first bombs fell on Batavia?", "keyword": "cassia"},  # page 359
    {"question": "Who is the police inspector in the town of Shahpur?", "keyword": "Keemat Lal"},  # page 426
    {"question": "What is the name of the house in Would Astley Return?", "keyword": "Undercliff"},  # page 502
    {"question": "What did the Punjabi gentleman who married the boy's mother deal in?", "keyword": "second-hand cars"},  # page 523
    {"question": "Which dog breeds did the narrator see at night besides a Retriever and a Peke?", "keyword": "Dachshund"},  # page 422
    {"question": "Which hillside lost its peace when a new road was built past the cottage?", "keyword": "Maplewood"},  # page 459
    {"question": "Why did Markham stay away from the outside world in daylight?", "keyword": "reticence"},  # page 545
    {"question": "Under which hotel's cellars does Markham live?", "keyword": "Empire Hotel"},  # page 545
    {"question": "What was the old faded negative a picture of?", "keyword": "maternal grandparents"},  # page 374
    {"question": "Who looked after the house while its owner went travelling?", "keyword": "Prem Bahadur"},  # page 502
    {"question": "How much money did the writer have in the bank in March 1975?", "keyword": "eight hundred rupees"},  # page 461
    {"question": "What did the crow do first thing each morning to break the night's silence?", "keyword": "lusty caw"},  # page 510
    {"question": "What kind of men passed by the ravine where the leopard was first seen?", "keyword": "charcoal burners"},  # page 262
    {"question": "What held the narrator spellbound when he heard a girl singing in the pines?", "keyword": "thrall"},  # page 340
    {"question": "How cold was the water in the pool the narrator dived into?", "keyword": "glacial"},  # page 563
    {"question": "What did the narrator compare the two railway lines to near the tunnel?", "keyword": "serpents"},  # page 257
]
 

 
os.makedirs(PDF_FOLDER, exist_ok=True)  # make sure the folder exists
 
 
# MODELS  (loaded only once, then reused for every question)
@st.cache_resource
def load_embedding_model():
    # turns text into numbers, so we can search by meaning
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
 
 
@st.cache_resource
def load_reranker_model():
    # reads question + chunk together and gives a relevance score (small, ~90 MB)
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
 
 
# SAVE AND LOAD CHROMADB
def save_pdfs_to_chromadb():
    """Read all PDFs, cut them into chunks, save them in ChromaDB."""
    docs = PyPDFDirectoryLoader(PDF_FOLDER).load()
    if len(docs) == 0:
        return None, []
 
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    chunks = filter_complex_metadata(chunks)  # ChromaDB only accepts simple metadata
 
    # delete the old saved data first, so we don't get duplicate chunks
    old_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=load_embedding_model(),
        persist_directory=DB_FOLDER,
    )
    old_db.delete_collection()
 
    # create a new database and save it on disk
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=load_embedding_model(),
        collection_name=COLLECTION_NAME,
        persist_directory=DB_FOLDER,
    )
    return vector_db, chunks
 
 
def load_saved_chromadb():
    """Open the ChromaDB saved earlier. Returns (None, []) if nothing is saved."""
    if not os.path.exists(DB_FOLDER):
        return None, []
 
    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=load_embedding_model(),
        persist_directory=DB_FOLDER,
    )
    saved = vector_db.get()  # all saved texts + their metadata
    texts = saved["documents"]
    metadatas = saved["metadatas"]
    if len(texts) == 0:
        return None, []
 
    # BM25 keeps its data in memory, so we rebuild the chunks from ChromaDB
    chunks = []
    for i in range(len(texts)):
        chunks.append(Document(page_content=texts[i], metadata=metadatas[i] or {}))
    return vector_db, chunks
 

# SEARCH  (hybrid search -> reranker -> context with sources)
def hybrid_search(vector_db, bm25, query):
    """
    Search 2 ways and merge the results:
      - vector search: finds chunks with similar MEANING
      - BM25 search:   finds chunks with the same exact WORDS
    Merge rule: a chunk gets more points the higher it is in a list.
    A chunk found by BOTH searches gets points twice, so it goes to the top.
    (The number 60 is just a standard value used for this method.)
    """
    vector_results = vector_db.similarity_search(query, k=SEARCH_K)
    keyword_results = bm25.invoke(query)
 
    points = {}          # chunk text -> points
    chunk_by_text = {}   # chunk text -> the chunk itself
 
    for results in [vector_results, keyword_results]:
        for position, chunk in enumerate(results):
            text = chunk.page_content
            chunk_by_text[text] = chunk
            points[text] = points.get(text, 0) + 1 / (60 + position + 1)
 
    best_texts = sorted(points, key=points.get, reverse=True)  # highest points first
    return [chunk_by_text[text] for text in best_texts[:SEARCH_K]]
 
 
def rerank_chunks(query, chunks):
    """Score every chunk, keep the best FINAL_K. Returns a list of (chunk, score)."""
    if len(chunks) == 0:
        return []
 
    pairs = []
    for chunk in chunks:
        pairs.append((query, chunk.page_content))
    scores = load_reranker_model().predict(pairs)
 
    scored_chunks = []
    for i in range(len(chunks)):
        scored_chunks.append((chunks[i], float(scores[i])))
 
    scored_chunks.sort(key=lambda pair: pair[1], reverse=True)  # best score first
    return scored_chunks[:FINAL_K]
 
 
def make_context(scored_chunks):
    """
    Turn the best chunks into text for the LLM.
    Each chunk starts with  [Source: file.pdf, page 3]  (used to show sources).
    Chunks with a low score are skipped. If none are left, we return a
    NO_RELEVANT_CONTEXT message, so the bot says "I don't know".
    """
    parts = []
    for chunk, score in scored_chunks:
        if score < MIN_SCORE:
            continue  # not relevant enough, skip it
        file_name = os.path.basename(chunk.metadata.get("source", "unknown"))
        page = chunk.metadata.get("page")
        if isinstance(page, int):
            page_number = page + 1  # PDF pages start from 0, humans start from 1
        else:
            page_number = "?"
        parts.append(f"[Source: {file_name}, page {page_number}]\n{chunk.page_content}")
 
    if len(parts) == 0:
        return "NO_RELEVANT_CONTEXT: nothing in the documents matches this question."
    return "\n\n".join(parts)
 
# AGENT
# data kept in the Streamlit session (same idea as your old code)
if "agent" not in st.session_state:
    st.session_state.agent = None
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "bm25" not in st.session_state:
    st.session_state.bm25 = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "tried_loading" not in st.session_state:
    st.session_state.tried_loading = False
 
 
def create_rag_agent(vector_db, chunks):
    """Create the keyword search + the tool + the agent, and keep them in session."""
    bm25 = BM25Retriever.from_documents(chunks, k=SEARCH_K)
    llm = ChatGroq(model="openai/gpt-oss-20b")
 
    @tool  # makes this function a tool that the agent can call
    def retrieve_context(query: str) -> str:
        """Search the uploaded PDF documents and return the most relevant parts."""
        candidates = hybrid_search(vector_db, bm25, query)   # top 10
        best_chunks = rerank_chunks(query, candidates)       # best 4
        return make_context(best_chunks)                     # text with sources
 
    system_prompt = """You are a helpful assistant that answers questions about the uploaded PDF documents.
Rules:
1. For every question about the documents, ALWAYS call the 'retrieve_context' tool first.
2. Answer ONLY using the text the tool returns. Do not use your own knowledge.
3. If the tool returns NO_RELEVANT_CONTEXT, or the answer is not in the text, reply exactly:
   "I don't know. I could not find this in the uploaded documents."
4. Keep the answer short and simple. Do not write the sources yourself, the app shows them."""
 
    st.session_state.vector_db = vector_db
    st.session_state.bm25 = bm25
    st.session_state.agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=InMemorySaver(),
    )
 
 
def get_sources(all_messages):
    """
    Find the file + page used for the LATEST question.
    The tool's reply contains lines like  [Source: file.pdf, page 3]
    """
    sources = []
    for message in reversed(all_messages):  # go from newest to oldest
        if message.type == "human":         # reached the user's question, stop
            break
        if message.type == "tool":
            found = re.findall(r"\[Source: ([^\]]+)\]", str(message.content))
            for source in found:
                if source not in sources:
                    sources.append(source)
    return sources
 
 
def show_message(role, content, sources=None):
    """Show one chat message (and its sources if there are any)."""
    with st.chat_message(role):
        st.markdown(content)
        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.write("- " + source)
 

# ACCURACY TEST
# 3 ways of searching, each returns the top FINAL_K chunks
def search_vector_only(query):
    return st.session_state.vector_db.similarity_search(query, k=FINAL_K)
 
 
def search_hybrid(query):
    chunks = hybrid_search(st.session_state.vector_db, st.session_state.bm25, query)
    return chunks[:FINAL_K]
 
 
def search_hybrid_and_rerank(query):
    chunks = hybrid_search(st.session_state.vector_db, st.session_state.bm25, query)
    scored_chunks = rerank_chunks(query, chunks)
    return [chunk for chunk, score in scored_chunks]
 
 
def count_correct(search_function):
    """For each test question: is the right keyword inside the top 4 chunks?"""
    correct = 0
    missed_questions = []
    for item in TEST_SET:
        found_chunks = search_function(item["question"])
        keyword = item["keyword"].lower()

        is_found = False
        for chunk in found_chunks:
            if keyword in chunk.page_content.lower():
                is_found = True

        if is_found:
            correct += 1
        else:
            # also show which pages were found, so we can see what went wrong
            pages = []
            for chunk in found_chunks:
                page = chunk.metadata.get("page")
                pages.append(str(page + 1) if isinstance(page, int) else "?")
            missed_questions.append(item["question"] + " (got pages: " + ", ".join(pages) + ")")
    return correct, missed_questions
 
# STREAMLIT SCREEN
# When the app starts: load the PDFs saved earlier (if any)
if st.session_state.agent is None and not st.session_state.tried_loading:
    st.session_state.tried_loading = True
    with st.spinner("Loading saved documents..."):
        saved_db, saved_chunks = load_saved_chromadb()
        if saved_db is not None:
            create_rag_agent(saved_db, saved_chunks)
 
# ---- Sidebar: upload PDFs + accuracy test ----
with st.sidebar:
    st.header("Your PDFs")
    uploaded = st.file_uploader(
        label="Select PDF files", type=["pdf"], accept_multiple_files=True
    )
 
    if st.button("Process PDFs"):
        if not uploaded:
            st.warning("Please select at least one PDF first.")
        else:
            with st.spinner("Processing... (first time can take a few minutes)"):
                # Streamlit keeps uploads in memory, so save them on disk first
                for file in uploaded:
                    with open(os.path.join(PDF_FOLDER, file.name), "wb") as f:
                        f.write(file.getvalue())  # wb = write binary (PDFs are not plain text)
 
                vector_db, chunks = save_pdfs_to_chromadb()
                if vector_db is None:
                    st.error("No readable PDF found.")
                else:
                    create_rag_agent(vector_db, chunks)
                    st.session_state.messages = []  # start a fresh chat
                    st.rerun()  # refresh the page so the chat appears
 
    st.caption("Saved PDFs:")
    for name in os.listdir(PDF_FOLDER):
        if name.endswith(".pdf"):
            st.caption("- " + name)
 
    st.divider()
    st.subheader("Accuracy test")
    st.caption("Edit TEST_SET at the top of the file first.")
    if st.button("Run accuracy test"):
        if st.session_state.vector_db is None:
            st.warning("Process your PDFs first.")
        else:
            with st.spinner("Testing..."):
                all_setups = [
                    ("1. Vector search only", search_vector_only),
                    ("2. Hybrid search", search_hybrid),
                    ("3. Hybrid + reranker", search_hybrid_and_rerank),
                ]
                for setup_name, setup_function in all_setups:
                    correct, missed_questions = count_correct(setup_function)
                    percent = 100 * correct / len(TEST_SET)
                    st.write(f"**{setup_name}**: {correct}/{len(TEST_SET)} = {percent:.0f}%")
                    for question in missed_questions:
                        st.caption("missed: " + question)
 
# ---- Main area: chat ----
st.title("Chat with your PDFs")
 
if st.session_state.agent is None:
    st.info("Upload PDFs in the sidebar and click 'Process PDFs' to start.")
else:
    for message in st.session_state.messages:  # show old messages
        show_message(message["role"], message["content"], message.get("sources"))
 
    query = st.chat_input("Ask anything related to uploaded document...")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        show_message("user", query)
 
        with st.spinner("Thinking..."):
            response = st.session_state.agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                {"configurable": {"thread_id": 1}},
            )
 
        answer = response["messages"][-1].content
        sources = get_sources(response["messages"])
 
        show_message("ai", answer, sources)
        st.session_state.messages.append(
            {"role": "ai", "content": answer, "sources": sources}
        )
 
