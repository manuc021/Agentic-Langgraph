from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

import os
import dotenv
dotenv.load_dotenv()

from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model

llm = ChatGroq(model="llama-3.1-8b-instant")

from langchain_tavily import TavilySearch

#State definition
class State(TypedDict):
    # Messages have the type "list". The `add_messages` (reducer) function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages:Annotated[list,add_messages]

#Ready-to-use tool
tool=TavilySearch(max_results=2)
# result = tool.invoke("What is LangGraph?")
#print(result)

#Custom tool
def multiply(a: int, b: int) -> int:
    """Multiply a and b

    Args:
        a (int): first number
        b (int): second number

    Returns:
        int: output of a multiplied by b
    """
    return a * b

#Binding tools to the LLM
tools = [tool, multiply]
llm_with_tool=llm.bind_tools(tools)

#Node definition
def tool_calling_llm(state: State):
   return {"messages": [llm_with_tool.invoke(state["messages"])]}

# Graph
builder = StateGraph(State)

#Adding nodes to the graph
builder.add_node("tool_calling_llm",tool_calling_llm)
builder.add_node("tools", ToolNode(tools))

#Defining the edges between the nodes
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition
)
builder.add_edge("tools","tool_calling_llm")
# builder.add_edge("tool_calling_llm",END)


## compile the graph
graph=builder.compile(checkpointer=memory)

## Visualize the graph
png_bytes = graph.get_graph().draw_mermaid_png()
with open("graph_react.png", "wb") as f:
    f.write(png_bytes)
    
config = {"configurable": {"thread_id":"1"}}
response=graph.invoke({"messages":"Hi, My name is Manu Chauhan."},config=config)

#response=graph.invoke({"messages":"Hello, My name is Manu."})
response=graph.invoke({"messages":"Hello,What is my name?."},config=config)
response=graph.invoke({"messages":"Do you remembermy name?."},config=config)

for m in response['messages']:
    m.pretty_print()
    
