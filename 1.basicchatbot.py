from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import os
import dotenv

dotenv.load_dotenv()

# Try to initialize Langfuse callback handler if available
try:
    from langfuse.langchain import CallbackHandler
    
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
    
    if not public_key or not secret_key:
        print("⚠️  Warning: LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY not set in .env")
        print("Running without Langfuse tracing.")
        callbacks = []
    else:
        # Initialize without parameters - reads from environment variables
        langfuse_handler = CallbackHandler()
        callbacks = [langfuse_handler]
        print(f"✓ Langfuse initialized: {host}")
except ImportError as e:
    print(f"⚠️  Langfuse import error: {e}")
    callbacks = []
except Exception as e:
    print(f"⚠️  Langfuse initialization error: {e}")
    callbacks = []

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    callbacks=callbacks  # Add Langfuse tracing if available
)

class State(TypedDict):
    messages: Annotated[list, add_messages]

# Node definitions
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

graph_builder = StateGraph(State)
graph_builder.add_node("llmchatbot", chatbot)
graph_builder.add_edge(START, "llmchatbot")
graph_builder.add_edge("llmchatbot", END)
graph = graph_builder.compile()

# Visualize the graph
png_bytes = graph.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(png_bytes)
print("Saved graph.png")

# Invoke with Langfuse tracing
response = graph.invoke({
    "messages": [HumanMessage(content="Hi")]
})

print("Chatbot response:", response["messages"][-1].content)

# Streaming response with Langfuse tracing
print("\nStreaming response:")
for event in graph.stream({"messages": [HumanMessage(content="Who is Virat kholi in 10 words??")]}):
    for value in event.values():
        if "messages" in value and value["messages"]:
            print(value["messages"][-1].content)
