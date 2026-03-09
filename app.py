import streamlit as st
import os
from dotenv import load_dotenv

# Import everything including the new initialize_brain function
from First import (
    memory_chain, 
    initialize_brain,  # ADD THIS
    load_transcript, 
    create_time_chunks, 
    format_docs,
    format_time,
    get_session_history,
    store
)

# Page config
st.set_page_config(
    page_title="Video RAG Chat",
    page_icon="🎥",
    layout="centered"
)

# Custom CSS for chat styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .stChatMessage[data-testid="stChatMessage-user"] {
        background-color: #2b313e;
    }
    .stChatMessage[data-testid="stChatMessage-assistant"] {
        background-color: #0e1117;
        border-left: 3px solid #ff4b4b;
    }
    .timestamp-badge {
        font-size: 0.75rem;
        color: #888;
        background: #1a1a1a;
        padding: 2px 6px;
        border-radius: 4px;
        margin-right: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "video_processed" not in st.session_state:
    st.session_state.video_processed = False
if "current_video_id" not in st.session_state:
    st.session_state.current_video_id = None

# Header
st.title("🎥 Video RAG Chat")
st.markdown("Chat with any YouTube video using AI")

# Sidebar for video input
with st.sidebar:
    st.header("📹 Video Settings")
    
    video_id = st.text_input(
        "Enter YouTube Video ID",
        placeholder="e.g., 8KCuHHeC_M0",
        help="The video ID is the part after 'v=' in YouTube URLs"
    )
    
    if st.button("🚀 Load Video", type="primary", use_container_width=True):
        if not video_id:
            st.error("Please enter a video ID")
        else:
            with st.spinner("Loading transcript..."):
                try:
                    # Reset for new video
                    if st.session_state.current_video_id != video_id:
                        st.session_state.messages = []
                        # Clear the chat history store for this session
                        if "user_1" in store:
                            del store["user_1"]
                    
                    # ⬇️⬇️⬇️ CALL initialize_brain HERE INSTEAD ⬇️⬇️⬇️
                    result = initialize_brain(video_id)
                    
                    # Check if result is error string
                    if isinstance(result, str):
                        st.error(result)
                    else:
                        st.session_state.video_processed = True
                        st.session_state.current_video_id = video_id
                        st.session_state.chunk_count = result
                        st.success(f"✅ Loaded {result} chunks from video!")
                        
                except Exception as e:
                    st.error(f"Error loading video: {str(e)}")
    
    # Show video info if loaded
    if st.session_state.video_processed:
        st.divider()
        st.markdown(f"**Current Video:** `{st.session_state.current_video_id}`")
        st.markdown(f"**Chunks:** `{st.session_state.chunk_count}`")
        
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if "user_1" in store:
                del store["user_1"]
            st.rerun()

    st.divider()
    st.markdown("**How to use:**")
    st.markdown("1. Paste YouTube Video ID")
    st.markdown("2. Click 'Load Video'")
    st.markdown("3. Start chatting!")

# Main chat area
if not st.session_state.video_processed:
    st.info("👈 Enter a YouTube Video ID in the sidebar to get started")
    
    # Example section
    with st.expander("📝 Example Video IDs to try"):
        st.code("8KCuHHeC_M0  # Python Tutorial")
        st.code("dQw4w9WgXcQ  # Never Gonna Give You Up")
        st.code("jNQXAC9IVRw  # Me at the zoo")
else:
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            # If assistant message has timestamps, render them nicely
            if message["role"] == "assistant" and "timestamps" in message:
                for ts in message["timestamps"]:
                    st.markdown(f"<span class='timestamp-badge'>⏱️ {ts}</span>", unsafe_allow_html=True)
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about the video..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response using YOUR brain
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Call your memory_chain exactly as you designed it
                    response = memory_chain.invoke(
                        {"question": prompt},
                        config={"configurable": {"session_id": "user_1"}}
                    )
                    
                    # Extract timestamps from response if present (basic regex)
                    import re
                    timestamps = re.findall(r'\d+\s*:\s*\d+', response)
                    
                    # Display response
                    st.markdown(response)
                    
                    # Store in session
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response,
                        "timestamps": timestamps
                    })
                    
                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg
                    })

# Footer
st.divider()
st.caption("Powered by your RAG brain 🧠 + Streamlit")