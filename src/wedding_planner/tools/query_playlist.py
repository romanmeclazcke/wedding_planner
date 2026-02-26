from langchain.tools import tool




@tool
def query_playlist(query: str) -> str:
    
    
    """Query a wedding playlist by its name.

    Args:
        playlist_name (str): The name of the playlist to query.

    Returns:
        str: Details about the queried playlist.
    """
    return f"Details for playlist '{query}': [Sample Playlist Data]"
