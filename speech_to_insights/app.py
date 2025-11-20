import streamlit as st
import os
from processing import process_audio

# --- Page Configuration ---
st.set_page_config(
    page_title="Multi-Language Speech-to-Insights",
    page_icon="🎙️",
    layout="wide"
)

# --- Main Application ---
st.title("Multi-Language Speech-to-Insights System 🎙️")
st.write(
    "Upload an audio file in any language, and this tool will transcribe it, "
    "translate it to English, analyze its sentiment, and provide a concise summary."
)

# --- Sidebar ---
with st.sidebar:
    st.header("About")
    st.write(
        "This application is a demonstration of a multi-language speech analysis pipeline. "
        "It uses state-of-the-art AI models for each step of the process."
    )
    st.header("Technologies Used")
    st.markdown("""
    - **Streamlit**: For the web interface.
    - **OpenAI Whisper**: For transcription.
    - **HuggingFace Transformers**:
        - `MarianMT`: For translation.
        - `DistilBERT`: For sentiment analysis.
        - `DistilBART`: For summarization.
    """)

# --- File Uploader and Processing ---
uploaded_file = st.file_uploader(
    "Choose an audio file...", 
    type=["mp3", "wav", "m4a", "flac"]
)

if uploaded_file is not None:
    # Save the uploaded file to a temporary location
    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)
    audio_path = os.path.join(uploads_dir, uploaded_file.name)
    
    with open(audio_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.audio(audio_path, format='audio/wav')

    # Process the audio file and display results
    with st.spinner("Analyzing audio... This may take a few moments depending on the file size."):
        try:
            insights = process_audio(audio_path)

            st.success("Analysis Complete!")

            # Display the results
            st.header("Results")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Sentiment")
                sentiment_label = insights['sentiment']['label']
                sentiment_score = insights['sentiment']['score']
                if sentiment_label == 'POSITIVE':
                    st.markdown(f"**<font color='green'>{sentiment_label}</font>** (Confidence: {sentiment_score:.2f})", unsafe_allow_html=True)
                elif sentiment_label == 'NEGATIVE':
                    st.markdown(f"**<font color='red'>{sentiment_label}</font>** (Confidence: {sentiment_score:.2f})", unsafe_allow_html=True)
                else:
                    st.markdown(f"**{sentiment_label}** (Confidence: {sentiment_score:.2f})")


            with col2:
                st.subheader("Detected Language")
                st.write(insights['language'].upper())

            st.subheader("Summary")
            st.write(insights['summary'])

            with st.expander("Show Full Transcription and Translation"):
                st.subheader("Original Transcription")
                st.text_area("", insights['transcription'], height=150)

                st.subheader("English Translation")
                st.text_area("", insights['translated_text'], height=150)

        except Exception as e:
            st.error(f"An error occurred during processing: {e}")
        finally:
            # Clean up the uploaded file
            if os.path.exists(audio_path):
                os.remove(audio_path)
