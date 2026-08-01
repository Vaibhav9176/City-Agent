import os
import requests
import streamlit as st

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient

load_dotenv()

# ----------------------------- PAGE CONFIG -----------------------------
st.set_page_config(
    page_title="City Intelligence Agent",
    page_icon="🌆",
    layout="centered",
)

st.markdown("""
<style>
.stChatMessage { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


# ----------------------------- TOOLS -----------------------------
@tool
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


@tool
def get_news(city: str) -> str:
    """GET LATEST NEWS ABOUT THE CITY"""
    tavily_client = st.session_state.tavily_client
    response = tavily_client.search(
        query=f"latest news in the {city}",
        search_depth="basic",
        max_results=3
    )
    results = response.get("results", [])
    if not results:
        return f"NO news found for {city}"

    news_list = []
    for r in results:
        title = r.get("title", "no title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        news_list.append(f"- **{title}**\n  🔗 {url}\n  📝 {snippet[:150]}...")

    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)


TOOLS = {"get_weather": get_weather, "get_news": get_news}


# ----------------------------- CACHED RESOURCES -----------------------------
@st.cache_resource
def get_llm():
    llm = ChatMistralAI(model="mistral-small-latest")
    return llm.bind_tools([get_weather, get_news])


# ----------------------------- SESSION STATE -----------------------------
defaults = {
    "messages": [],        # LangChain message history sent to the LLM
    "chat_log": [],        # display-friendly log for the UI
    "turn_active": False,  # True while an agent turn is being processed
    "loop_count": 0,       # safety cap on tool-call rounds per turn
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "tavily_client" not in st.session_state:
    st.session_state.tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

llm_with_tools = get_llm()


# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.header("🌆 City Intelligence Agent")
    st.caption("Ask about the weather or the latest news in any city.")

    st.divider()
    st.subheader("API keys")
    for var, label in [
        ("OPENWEATHER_API_KEY", "OpenWeather"),
        ("TAVILY_API_KEY", "Tavily"),
        ("MISTRAL_API_KEY", "Mistral"),
    ]:
        ok = bool(os.getenv(var))
        st.write(("✅ " if ok else "❌ ") + label)

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_log = []
        st.session_state.turn_active = False
        st.session_state.loop_count = 0
        st.rerun()


# ----------------------------- HEADER -----------------------------
st.title("🌆 City Intelligence Agent")
st.caption("Powered by Mistral · OpenWeather · Tavily")


# ----------------------------- RENDER CHAT HISTORY -----------------------------
for entry in st.session_state.chat_log:
    role = entry["role"]
    if role == "tool":
        with st.chat_message("assistant", avatar="🛠️"):
            st.markdown(f"**{entry['tool_name']}** called")
            with st.expander("View result"):
                st.write(entry["content"])
    else:
        avatar = "🧑" if role == "user" else "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(entry["content"])


# ----------------------------- AGENT STEP -----------------------------
def run_llm_step():
    """Call the LLM once. Either produces a final answer or runs tool calls automatically."""
    if st.session_state.loop_count >= 5:
        st.session_state.chat_log.append({
            "role": "assistant",
            "content": "⚠️ Reached the tool-call limit for this turn, stopping here."
        })
        st.session_state.turn_active = False
        st.session_state.loop_count = 0
        return

    with st.spinner("Thinking..."):
        result = llm_with_tools.invoke(st.session_state.messages)

    st.session_state.messages.append(result)
    st.session_state.loop_count += 1

    if result.tool_calls:
        # NO APPROVAL STEP -- tools run automatically
        for tool_call in result.tool_calls:
            tool_name = tool_call["name"]
            tool_result = TOOLS[tool_name].invoke(tool_call["args"])
            st.session_state.messages.append(ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            ))
            st.session_state.chat_log.append({
                "role": "tool",
                "tool_name": tool_name,
                "content": tool_result,
            })
        # loop will continue on next rerun since turn_active stays True
    else:
        st.session_state.chat_log.append({"role": "assistant", "content": result.content})
        st.session_state.turn_active = False
        st.session_state.loop_count = 0


# ----------------------------- CONTINUE THE TURN IF ACTIVE -----------------------------
if st.session_state.turn_active:
    run_llm_step()
    st.rerun()

# ----------------------------- CHAT INPUT -----------------------------
else:
    user_input = st.chat_input("Ask about a city's weather or news...")
    if user_input:
        st.session_state.messages.append(HumanMessage(content=user_input))
        st.session_state.chat_log.append({"role": "user", "content": user_input})
        st.session_state.turn_active = True
        st.session_state.loop_count = 0
        st.rerun()