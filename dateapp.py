import os
print(1)
import requests
print(2)
import streamlit as st
print(3)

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

# st.markdown("""
# <style>
# .stChatMessage { border-radius: 12px; }
# .approval-card {
#     border: 1px solid #3a3a3a;
#     border-radius: 12px;
#     padding: 16px 20px;
#     background-color: rgba(250, 173, 20, 0.06);
#     margin-bottom: 10px;
# }
# .approval-title { font-weight: 600; font-size: 1.05rem; margin-bottom: 4px; }
# .approval-args { color: #9a9a9a; font-size: 0.85rem; margin-bottom: 10px; }
# </style>
# """, unsafe_allow_html=True)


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
    "pending_queue": [],   # tool calls waiting for approval
    "turn_active": False,  # True while an agent turn is being processed
    "loop_count": 0,       # safety cap on tool-call rounds per turn
    "auto_approve": False,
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
    st.subheader("Settings")
    st.session_state.auto_approve = st.toggle(
        "Auto-approve tool calls",
        value=st.session_state.auto_approve,
        help="Skip manual approval and let the agent call tools automatically.",
    )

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
        st.session_state.pending_queue = []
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
            st.markdown(f"**{entry['tool_name']}** → {entry['status']}")
            with st.expander("View result"):
                st.write(entry["content"])
    else:
        avatar = "🧑" if role == "user" else "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(entry["content"])


# ----------------------------- AGENT STEP -----------------------------
def run_llm_step():
    """Call the LLM once. Either produces a final answer or queues tool calls."""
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
        st.session_state.pending_queue = list(result.tool_calls)
    else:
        st.session_state.chat_log.append({"role": "assistant", "content": result.content})
        st.session_state.turn_active = False
        st.session_state.loop_count = 0


def execute_tool_call(tool_call):
    tool_name = tool_call["name"]
    tool_result = TOOLS[tool_name].invoke(tool_call["args"])
    st.session_state.messages.append(ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call["id"]
    ))
    st.session_state.chat_log.append({
        "role": "tool",
        "tool_name": tool_name,
        "status": "✅ approved & executed",
        "content": tool_result,
    })


def deny_tool_call(tool_call):
    st.session_state.messages.append(ToolMessage(
        content="Tool call denied by user.",
        tool_call_id=tool_call["id"]
    ))
    st.session_state.chat_log.append({
        "role": "tool",
        "tool_name": tool_call["name"],
        "status": "🚫 denied by user",
        "content": "No result — the user did not approve this tool call.",
    })


# ----------------------------- APPROVAL UI (if a tool call is pending) -----------------------------
if st.session_state.pending_queue:
    tc = st.session_state.pending_queue[0]

    if st.session_state.auto_approve:
        execute_tool_call(tc)
        st.session_state.pending_queue.pop(0)
        st.rerun()
    else:
        with st.container():
            st.markdown(f"""
            <div class="approval-card">
                <div class="approval-title">🛠️ Agent wants to call <code>{tc['name']}</code></div>
                <div class="approval-args">Arguments: {dict(tc['args'])}</div>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            if col1.button("✅ Approve", use_container_width=True, key=f"approve-{tc['id']}"):
                execute_tool_call(tc)
                st.session_state.pending_queue.pop(0)
                st.rerun()
            if col2.button("🚫 Deny", use_container_width=True, key=f"deny-{tc['id']}"):
                deny_tool_call(tc)
                st.session_state.pending_queue.pop(0)
                st.rerun()

# ----------------------------- CONTINUE THE TURN IF NO PENDING APPROVAL -----------------------------
elif st.session_state.turn_active:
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