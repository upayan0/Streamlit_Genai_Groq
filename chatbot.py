from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main {
        background-color: #0f172a;
    }
    .stChatMessage {
        padding: 12px;
        border-radius: 12px;
        margin-bottom: 10px;
    }
    .stChatMessage[data-testid="chat-message-user"] {
        background-color: #1e293b;
        color: white;
    }
    .stChatMessage[data-testid="chat-message-assistant"] {
        background-color: #020617;
        color: #e5e7eb;
    }
    h1 {
        text-align: center;
        color: #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Title
st.title("💬 Generative AI Chatbot")

# Sidebar
with st.sidebar:
    st.header("🤖 About")
    st.write(
        "This chatbot is powered by **LLaMA 3.3 (70B)** using **Groq + LangChain**."
    )
    if st.button("🧹 Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Initialize LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,  # slightly more natural responses
)

# Chat input
user_prompt = st.chat_input("Ask me anything...")

if user_prompt:
    # Show user message
    st.chat_message("user").markdown(user_prompt)
    st.session_state.chat_history.append(
        {"role": "user", "content": user_prompt}
    )

    # LLM response
    response = llm.invoke(
        [
            {"role": "system", "content": "You are a helpful, concise assistant."},
            *st.session_state.chat_history,
        ]
    )

    assistant_response = response.content
    st.session_state.chat_history.append(
        {"role": "assistant", "content": assistant_response}
    )

    # Show assistant message
    with st.chat_message("assistant"):
        st.markdown(assistant_response)
