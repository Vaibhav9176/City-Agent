from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_mistralai import ChatMistralAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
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
tools = {
    "get_weather": get_weather,
    "get_news": get_news
}
llm_with_tool = llm.bind_tools([get_weather, get_news])

# AGENT LOOP
messages = []
print("City intelligence System")
print("TYPE EXIT TO QUIT")

while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break
    messages.append(HumanMessage(content=user_input))

    # safety cap so a stuck loop can't run forever
    for _ in range(5):
        result = llm_with_tool.invoke(messages)
        messages.append(result)

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call['name']
                # confirm = input(f"Agent wants to call '{tool_name}'. Approve? (yes/no): ")

                # if confirm.lower() != "yes":
                #     messages.append(ToolMessage(
                #         content="Tool call denied by user.",
                #         tool_call_id=tool_call["id"]
                #     ))
                #     continue

                tool_result = tools[tool_name].invoke(tool_call["args"])
                messages.append(ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                ))
            # after handling all tool calls, loop back so the LLM can respond using the results
            continue
        else:
            print(f"bot : {result.content}")
            break