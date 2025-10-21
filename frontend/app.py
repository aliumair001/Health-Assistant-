import streamlit as st
import requests

st.set_page_config(page_title="Health Assistant", page_icon="💬")

BACKEND_URL = "http://localhost:8000"  # or 8001 if using the new file

def initialize_session_state():
    if 'conversation_id' not in st.session_state:
        st.session_state.conversation_id = None
    if 'messages' not in st.session_state:
        st.session_state.messages = []

def send_message(message, conversation_id=None):
    try:
        payload = {
            "message": message,
            "conversation_id": conversation_id
        }
        response = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            st.error("Error sending message")
            return None
    except requests.exceptions.RequestException:
        st.error("Backend server not running")
        return None

def main():
    initialize_session_state()
    
    st.title(" Health Assistant Chatbot")
    st.write("Ask me about health, symptoms, or wellness advice")
    
    # Display messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Type your health question here..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        
        # Get assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = send_message(
                    prompt, 
                    st.session_state.conversation_id  # Only 2 arguments now
                )
                
                if response:
                    st.session_state.conversation_id = response["conversation_id"]
                    assistant_msg = response["reply"]
                    st.session_state.messages.append({"role": "assistant", "content": assistant_msg})
                    st.write(assistant_msg)
                else:
                    error_msg = "Sorry, I'm unable to respond right now. Please check if the backend server is running."
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    st.write(error_msg)

if __name__ == "__main__":
    main()