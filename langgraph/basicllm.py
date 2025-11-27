import os
from typing import List, TypedDict
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langchain_google_genai import GoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv 

load_dotenv()

#state
class AgentState(BaseModel):
    message: List[HumanMessage]

#nodes

llm = GoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))

def hello_world(state:AgentState) -> AgentState:
    response = llm.invoke(state.message)
    print(f"\nAI: {response}")
    return state 

#graph

graph = StateGraph(AgentState)

graph.add_node("hello_world", hello_world)

graph.add_edge(START, "hello_world")
graph.add_edge("hello_world", END)

app = graph.compile()

user_input = input("Enter: ")
while user_input != "exit":
   app.invoke({"message": [HumanMessage(content=user_input)]})
   user_input = input("Enter: ")

