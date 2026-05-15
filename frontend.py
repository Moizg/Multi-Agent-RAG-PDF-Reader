import streamlit as st
import requests

# 1. Page Configuration
st.set_page_config(page_title="RAG Agent Chat", page_icon="🤖")
st.title("Agentic RAG PDF Chatbot")
st.caption("Powered by Llama 3, FastAPI, and ChromaDB")

# 2. Initialize Chat History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. Display Previous Messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Chat Input Box
if prompt := st.chat_input("Ask a question about the Computer Science book..."):
    
    # Display the user's question immediately
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 5. Send Request to FastAPI Backend
    with st.chat_message("assistant"):
        # This spinner shows the user that the Validator/Generator loop is running
        with st.spinner("Agents are thinking and verifying..."):
            try:
                # We hit the endpoint we made in Phase 5
                response = requests.post("http://localhost:8000/query", json={"question": prompt})
                response.raise_for_status() # Check for errors
                
                data = response.json()
                answer = data["answer"]
                status = data["status"]
                attempts = data["attempts"]
                
                # Format a nice looking output
                final_reply = f"{answer}\n\n---\n*Status: {status} | Internal Attempts: {attempts}*"
                
                st.markdown(final_reply)
                
                # Add assistant response to history
                st.session_state.messages.append({"role": "assistant", "content": final_reply})
                
            except Exception as e:
                st.error(f"🚨 Failed to connect to the backend. Make sure Docker is running! Error: {e}")