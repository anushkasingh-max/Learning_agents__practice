from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, List

# 1. Define state
class State(TypedDict):
    messages: List

# 2. LLM
import os
from langchain_groq import ChatGroq

os.environ["GROQ_API_KEY"] = "api_key_here"  # ideally via getpass

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# 3. Node: chatbot
def chatbot(state: State):
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

# 4. Node: tools
def tools(state: State):
    return {"messages": state["messages"] + [AIMessage(content="Tool result here")]}

# 5. Build graph
builder = StateGraph(State)

builder.add_node("chatbot", chatbot)
builder.add_node("tools", tools)

builder.set_entry_point("chatbot")
builder.add_edge("chatbot", "tools")
builder.add_edge("tools", "__end__")

graph = builder.compile()

# 6. REQUIRED for langgraph dev
app = graph