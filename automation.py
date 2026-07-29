from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_mistralai import ChatMistralAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain.agents import create_agent

from rich import print
from tavily import TavilyClient


@tool  # to get weather info
def get_weather(city: str) -> str:
    """GET CURRENT WEATHER OF THE GIVEN CITY"""
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric"

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"ERROR : {data.get('message', 'Could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {desc}, {temp}°C"


# news tool
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def get_news(city: str) -> str:
    """GET LATEST NEWS ABOUT THE CITY"""
    response = tavily_client.search(
        query=f"latest news in the {city}",
        search_depth="basic",
        max_results=3
    )
    results = response.get("results", [])
    if not results:
        return f"NO news found for that {city}"

    news_list = []
    for r in results:
        title = r.get("title", "no title")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(
            f"- {title}\n  🔗 {url}\n  📝 {snippet[:100]}..."
        )
    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)


llm = ChatMistralAI(model="mistral-small-latest")
agent=create_agent(
    llm,
    tools=[get_weather,get_news],
    system_prompt="YOU ARE A HELPFUL CITY ASSISTANT"
)
print("City Agent | Type exit to quit")
while True:
    user_input=input("YOU : ")
    if user_input.lower()=="exit":
        break
    result=agent.invoke({
        "messages" : [{"role":"user","content":user_input}]
    })
    print(result['messages'][-1].content)