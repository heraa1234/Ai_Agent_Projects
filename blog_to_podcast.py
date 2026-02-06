import os
import streamlit as st

from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.models.ollama import Ollama
from agno.tools.firecrawl import FirecrawlTools
from elevenlabs import ElevenLabs

# -------------------------------------------------
# Streamlit Page Setup
# -------------------------------------------------
st.set_page_config(
    page_title="📰 ➡️ 🎙️ Blog to Podcast",
    page_icon="🎙️",
    layout="centered"
)

st.title("📰 ➡️ 🎙️ Blog to Podcast Agent")

# -------------------------------------------------
# Sidebar – API Keys
# -------------------------------------------------
st.sidebar.header("🔑 API Keys")

elevenlabs_key = st.sidebar.text_input(
    "ElevenLabs API Key",
    type="password"
)

firecrawl_key = st.sidebar.text_input(
    "Firecrawl API Key",
    type="password"
)

# -------------------------------------------------
# Blog URL Input
# -------------------------------------------------
url = st.text_input(
    "Enter Blog URL",
    placeholder="https://example.com/blog-post"
)

# -------------------------------------------------
# Generate Button
# -------------------------------------------------
generate = st.button(
    "🎙️ Generate Podcast",
    disabled=not all([elevenlabs_key, firecrawl_key])
)

if generate:
    if not url.strip():
        st.warning("Please enter a valid blog URL.")
        st.stop()

    with st.spinner("Scraping blog and generating podcast..."):
        try:
            # -----------------------------------------
            # Set Firecrawl API Key
            # -----------------------------------------
            os.environ["FIRECRAWL_API_KEY"] = firecrawl_key

            # -----------------------------------------
            # Create Ollama Agent
            # -----------------------------------------
            agent = Agent(
                name="Blog Summarizer",
                model=Ollama(
                    id="llama3",  # you can switch to mistral / phi3
                    host="http://localhost:11434"
                ),
                tools=[FirecrawlTools()],
                instructions=[
                    "Scrape the given blog URL.",
                    "Create a spoken, conversational podcast summary.",
                    "Limit output to 2000 characters.",
                    "Do not include markdown or bullet points."
                ],
            )

            # -----------------------------------------
            # Run Agent
            # -----------------------------------------
            response: RunOutput = agent.run(
                f"Summarize this blog post for a podcast: {url}"
            )

            summary = response.content if hasattr(response, "content") else str(response)

            if not summary or len(summary.strip()) == 0:
                st.error("Failed to generate summary.")
                st.stop()

            # -----------------------------------------
            # ElevenLabs Text-to-Speech
            # -----------------------------------------
            tts_client = ElevenLabs(api_key=elevenlabs_key)

            audio_stream = tts_client.text_to_speech.convert(
                text=summary,
                voice_id="JBFqnCBsd6RMkjVDRZzb",
                model_id="eleven_multilingual_v2"
            )

            audio_bytes = b"".join(chunk for chunk in audio_stream if chunk)

            # -----------------------------------------
            # Output
            # -----------------------------------------
            st.success("Podcast generated successfully 🎧")
            st.audio(audio_bytes, format="audio/mp3")

            st.download_button(
                label="⬇️ Download Podcast",
                data=audio_bytes,
                file_name="podcast.mp3",
                mime="audio/mp3"
            )

            with st.expander("📄 Podcast Script"):
                st.write(summary)

        except Exception as e:
            st.error(f"Something went wrong: {e}")
