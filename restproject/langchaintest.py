from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent

load_dotenv()  # Reads GROQ_API_KEY from .env

llm = ChatGroq(
    model="openai/gpt-oss-120b",  # or "openai/gpt-oss-20b" / "llama-3.3-70b-versatile"
    temperature=0.2,
    max_retries=2,
)

# 1. Direct LLM call
response = llm.invoke([
    ("system", "You are a concise Python assistant."),
    ("human", "Explain list comprehensions in one sentence."),
])
print(response.content)

# 2. Agent call (requires importing create_react_agent and defining tools)
tools = []  # Add @tool functions here if you want the agent to use tools
agent = create_agent(llm, tools=tools)

agent_response = agent.invoke({
    "messages": [
        ("system", "You are a dress designer."),
        ("human", "tell me indian customs"),
    ]
})
print(agent_response["messages"][-1].content)