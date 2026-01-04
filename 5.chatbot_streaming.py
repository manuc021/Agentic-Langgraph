import os
import dotenv
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch

memory = MemorySaver()
dotenv.load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant")

#State definition
class State(TypedDict):
    # Messages have the type "list". The `add_messages` (reducer) function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages:Annotated[list,add_messages]
    
    
def superbot(state:State):
    return {"messages":[llm.invoke(state['messages'])]}

graph=StateGraph(State)

## node
graph.add_node("SuperBot",superbot)
## Edges

graph.add_edge(START,"SuperBot")
graph.add_edge("SuperBot",END)

graph_builder=graph.compile(checkpointer=memory)

## Visualize the graph
png_bytes = graph_builder.get_graph().draw_mermaid_png()
with open("graph_stream.png", "wb") as f:
    f.write(png_bytes)
    
    
## Invocation

config = {"configurable": {"thread_id": "1"}}

graph_builder.invoke({'messages':"Hi,My name is Manu And I like cricket"},config)

# for m in response['messages']:
#     m.pretty_print()
    
    
# # Create a thread
# config = {"configurable": {"thread_id": "3"}}

# # for chunk in graph_builder.stream({'messages':"Hi,My name is Krish And I like cricket"},config,stream_mode="updates"):
# #     print(chunk)

# for chunk in graph_builder.stream({'messages':"Hi,My name is Krish And I like cricket"},config,stream_mode="values"):
#     print(chunk)
    
    
# Create a thread
config = {"configurable": {"thread_id": "4"}}

# for chunk in graph_builder.stream({'messages':"Hi,My name is Krish And I like cricket"},config,stream_mode="updates"):
#     print(chunk)

# for chunk in graph_builder.stream({'messages':"Hi,My name is Krish And I like cricket"},config,stream_mode="update"):
#     print(chunk)
   
# print("-----  New Stream Mode: values  -----")

# for chunk in graph_builder.stream({'messages':"I also like football"},config,stream_mode="values"):
#     print(chunk)
    
import asyncio

config = {"configurable": {"thread_id": "5"}}

async def main():
    async for event in graph_builder.astream_events(
        {"messages": ["Hi My name is Manu Chauhan and I like to play cricket"]},
        config,
        version="v2",
    ):
        print(event)

if __name__ == "__main__":
    asyncio.run(main())
