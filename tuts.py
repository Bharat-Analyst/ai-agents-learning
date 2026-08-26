import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain.agents import create_react_agent, AgentExecutor, BaseMultiActionAgent
from langchain import hub
from tavily import TavilyClient
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
import requests
from langchain.tools import tool


load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
CHAT_GROQ_KEY = os.getenv("CHAT_GROQ_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

#search tool
search_tool = TavilySearchResults(max_results = 2)
#results = search_tool.invoke("What year it is right now")

@tool
def get_weather (city : str) -> dict:
    """Get the current weather in a specific city, including temperature, humidity, conditions, and local time."""

    

    url = f"https://api.weatherstack.com/current?access_key={WEATHER_API_KEY}&query={city}"
    response = requests.get(url)
    data = response.json()

    temperature = data["current"]["temperature"]
    humidity = data["current"]["humidity"]
    weather_description = data["current"]["weather_descriptions"][0]
    localtime = data["location"]["localtime"]

    return {
        "temperature": temperature,
        "humidity": humidity,
        "weather_description": weather_description,
        "localtime": localtime
    }


@tool
def get_news (topic : str) -> list:
    """Get the latest news articles about a topic. Returns the headline, source, publish date and URL for each article."""

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": topic,
        "apiKey": NEWS_API_KEY,
        "pageSize": 5,
        "sortBy": "publishedAt",
        "language": "en"
    }
    response = requests.get(url, params=params)
    data = response.json()

    if data.get("status") != "ok":
        return [{"error": data.get("message", "Could not fetch news")}]

    return [
        {
            "title": article["title"],
            "source": article["source"]["name"],
            "published_at": article["publishedAt"],
            "url": article["url"]
        }
        for article in data["articles"]
    ]







#Prompt Intialization
prompt = hub.pull('hwchase17/react')
#Create Tools

tools = [search_tool, get_weather, get_news]

#LLM CLIENT and Intialization
llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key= CHAT_GROQ_KEY
)
#llm_result = llm.invoke("What year it is right now")
#print(llm_result.content)

#create agent

agent = create_react_agent(
    llm = llm,
    prompt=prompt,
    tools=tools
)

#agent_executor

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

response = agent_executor.invoke(
    {
        "input":"what is the weather like in chicago today give me today's today too with the weather"
    }
)



print(response["output"])