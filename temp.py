import os
import re
from typing import TypedDict, List
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import re
from typing import TypedDict, List
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain.tools import tool
from langgraph.graph import MessagesState

# LangSmith config
os.environ["LANGCHAIN_API_KEY"]="api_key"
os.environ["LANGCHAIN_PROJECT"]="project_name"
os.environ["LANGCHAIN_TRACING_V2"]="true"

os.environ["GROQ_API_KEY"]="api_key"
llm = ChatGroq(model="openai/gpt-oss-120b")

def get_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore.as_retriever(search_kwargs={"k": 3})

from langchain.tools import tool

@tool
def retrieve_context(query: str) -> str:
    """Retrieve relevant documents from FAISS vector store."""
    
    retriever = get_retriever()
    docs = retriever.invoke(query)

    if not docs:
        return "NO_CONTEXT_FOUND"

    return "\n\n".join(
    f"{doc.page_content} (Section {doc.metadata.get('section', 'Unknown')}, Page {doc.metadata.get('page', 'Unknown')})"
    for doc in docs
)
tools=[retrieve_context]
llm_with_tools=llm.bind_tools(tools)

from langchain_core.messages import SystemMessage

def agent(state: MessagesState):
    system_prompt = """
    You are a controller agent.

    You MUST call the retrieve_context tool.
    Do NOT answer the question yourself.
    """

    messages = [SystemMessage(content=system_prompt)] + state["messages"]

    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}

from langchain_core.messages import AIMessage

def reason(state: MessagesState):
    messages = state["messages"]

    question = messages[0].content

    # get latest tool output
    tool_messages = [m for m in messages if m.type == "tool"]
    context = tool_messages[-1].content if tool_messages else ""

    prompt = f"""
    You are a RAG reasoning agent.

    STRICT RULES:
    1. Use ONLY the given context
    2. Include citations like [Chunk X]
    3. If possible, present answer in TABLE format
    4. Do NOT add external knowledge
    5. If answer is NOT in context, say EXACTLY:
   "NO_ANSWER_FROM_CONTEXT"

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    return {
        "messages": messages + [AIMessage(content=response.content)]
    }

def verify(state: MessagesState):
    messages = state["messages"]

    question = messages[0].content
    answer = messages[-1].content

    # extract tool outputs (context)
    context = "\n\n".join(
        m.content for m in messages if m.type == "tool"
    )

    prompt = f"""
    Check if the answer is supported by the context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    {answer}

    Reply YES or NO.
    """

    result = llm.invoke(prompt)
    verified = "yes" in result.content.lower()

    return {
        "messages": messages,
        "verified": verified,
        "retries": state.get("retries", 0) + 1
    }

#router
MAX_RETRIES = 2

def should_continue(state: MessagesState):
    last_message = state["messages"][-1]

    # Step 1: If tool call → go to tool node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # Step 2: If no tool call → verify answer
    return "verify"

def route_after_verify(state):
    if state["verified"] or state["retries"] >= MAX_RETRIES:
        return "end"
    return "agent"

builder=StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))
builder.add_node("verify", verify)

builder.set_entry_point("agent")

def should_continue(state: MessagesState):
    return "tools"

builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools"
    }
)
builder.add_edge("tools", "reason")
builder.add_node("reason", reason)
builder.add_edge("reason", "verify")

# After verify → decide retry or end
builder.add_conditional_edges(
    "verify",
    route_after_verify,
    {
        "agent": "agent",
        "end": END
    }
)

graph = builder.compile()