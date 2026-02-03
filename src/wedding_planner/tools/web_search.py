from langchain.tools import tool
from tavily import TavilyClient
from typing import Dict, Any
from dotenv import load_dotenv
import os


load_dotenv()



taviliClient = TavilyClient(api_key=os.getenv('TAVILY_API_KEY'))


@tool
def web_search(query: str) -> Dict[str, Any]:
    """ Search on web the information about the query """
    
    return taviliClient.search(query=query)