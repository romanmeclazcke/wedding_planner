from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

client = MultiServerMCPClient(
    {
        "travel_server": {
            "transport": "streamable_http",
            "url": "https://mcp.kiwi.com",
        }
    }
)

tools = asyncio.run(client.get_tools())

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="You are a Venue Agent. Use travel_server tools when useful.",
)
