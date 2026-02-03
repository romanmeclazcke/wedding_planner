from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from wedding_planner.tools.web_search import web_search

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt=(
        "You are an expert flight booking assistant. "
        "You help users find and book flights based on their preferences and requirements."
    ),
)


response = agent.invoke(
    {"messages": [{"role": "user", "content": "Find me a flight from Buenos Aires, Argentina to New Yourk next month."}]}
)

print(response)