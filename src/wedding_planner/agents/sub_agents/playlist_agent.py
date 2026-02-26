from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from wedding_planner.tools.query_playlist import query_playlist

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

agent = create_agent(
    model=model,
    system_prompt=" You are an expert playlist creator. You help users create personalized playlists based on their music preferences and moods."
    " Use your knowledge of music genres, artists, and songs to curate the perfect playlist for any occasion.",
    tools=[query_playlist]
)

