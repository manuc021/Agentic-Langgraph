from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

import os
import dotenv
dotenv.load_dotenv()

from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model

llm = ChatGroq(model="llama-3.1-8b-instant")
 
class State(TypedDict):
    # Messages have the type "list". The `add_messages` (reducer) function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages:Annotated[list,add_messages]


#Node definitions
def chatbot(state: State):
   return {"messages": [llm.invoke(state["messages"])]}


graph_builder = StateGraph(State)

#Adding nodes to the graph
graph_builder.add_node("llmchatbot", chatbot)

#Defining the edges between the nodes
graph_builder.add_edge(START, "llmchatbot")
graph_builder.add_edge("llmchatbot", END)

#compiling the graph
graph = graph_builder.compile()

## Visualize the graph
png_bytes = graph.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(png_bytes)

print("Saved graph.png")

response = graph.invoke({
    "messages": ["Hi"]
})

print("Chatbot response:", response["messages"][-1].content)


#Streaming response example

for event in graph.stream({"messages":"Hi How are you?"}):
    for value in event.values():
        print(value["messages"][-1].content)