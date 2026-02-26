import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from wedding_planner.agents_conectors.agent_connectors import (
    update_state,
    search_flights,
    search_venues,
    search_playlist,
)
from wedding_planner.states.wedding_state import WeedingState

load_dotenv()


model = ChatOpenAI(model="gpt-4o-mini")

agent = create_agent(
    model=model,
    state_schema=WeedingState,
    system_prompt=(
        "You are a wedding coordinator. Delegate tasks to your specialists for flights, venues and playlists. "
        "First extract all needed details from the conversation and infer reasonable defaults if anything is missing: "
        "venue_type='general', playlist_query from mood or 'wedding party playlist', travel_date = wedding_date minus any stated offset. "
        "Do NOT ask the user follow-up questions; proceed with your best inference. "
        "Call update_state exactly once with a complete patch before any searches. "
        "After update_state succeeds, call search_flights, search_venues, and search_playlist (each at most once). "
        "Then provide a concise coordinated plan and stop."
    ),
    tools=[update_state, search_flights, search_venues, search_playlist],
)


async def main():
    response = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "I want to plan a wedding in Paris for 10 guests, the date of wedding will be october 10 of 2027.We need to travel 10 days in advance the origin of travel will be Madrid and the Destintation is Paris, the origin and destintation airport isn't important,  I need to find a venue, the genre will be jazz and I want to find a playlist for the party. I also need to find flights for my guests."
                }
            ]
        },
        config={"recursion_limit": 16},
    )
    print(response["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
