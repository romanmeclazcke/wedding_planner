from langchain.agents import AgentState

class WeedingState(AgentState):
    origin: str
    destination: str
    wedding_date: str
    travel_date: str
    guests_count: int
    mood: str
    venue_type: str
    playlist_query: str
