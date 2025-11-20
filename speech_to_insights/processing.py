import os
from transformers import pipeline, MarianMTModel, MarianTokenizer
import whisper
import torch

# Ensure the cache directory exists
CACHE_DIR = os.path.join(os.getcwd(), ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def transcribe_audio(audio_path):
    """
    Transcribes the given audio file to text using Whisper.
    """
    print("Loading Whisper model...")
    # Using the base model for a good balance of speed and accuracy
    model = whisper.load_model("base") 
    print("Transcribing audio...")
    result = model.transcribe(audio_path)
    print("Transcription complete.")
    return result["text"], result["language"]

def translate_text(text, src_lang):
    """
    Translates text from a source language to English.
    """
    # This is a simplified language code mapping.
    # MarianMT models use specific language codes.
    # For a real-world app, this would need to be more robust.
    # Example: 'en' -> 'en', 'fr' -> 'fr', 'es' -> 'es'
    # We will try to find a model that supports the detected language.
    
    model_name = f'Helsinki-NLP/opus-mt-{src_lang}-en'
    
    try:
        print(f"Loading translation model: {model_name}")
        tokenizer = MarianTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR)
        model = MarianMTModel.from_pretrained(model_name, cache_dir=CACHE_DIR)
        
        print("Translating text...")
        translated_tokens = model.generate(**tokenizer(text, return_tensors="pt", padding=True))
        translated_text = [tokenizer.decode(t, skip_special_tokens=True) for t in translated_tokens][0]
        print("Translation complete.")
        return translated_text
    except Exception as e:
        print(f"Could not find a translation model for '{src_lang}' to 'en'. Error: {e}")
        return "Translation not available for the detected language."


def analyze_sentiment(text):
    """
    Analyzes the sentiment of the given text.
    """
    print("Loading sentiment analysis model...")
    # Using a distilled version of BERT for speed
    sentiment_pipeline = pipeline(
        "sentiment-analysis", 
        model="distilbert-base-uncased-finetuned-sst-2-english",
        cache_dir=CACHE_DIR
    )
    print("Analyzing sentiment...")
    result = sentiment_pipeline(text)[0]
    print("Sentiment analysis complete.")
    return result['label'], result['score']

def summarize_text(text):
    """
    Summarizes the given text.
    """
    print("Loading summarization model...")
    # Using a model fine-tuned for summarization
    summarizer_pipeline = pipeline(
        "summarization", 
        model="sshleifer/distilbart-cnn-12-6",
        cache_dir=CACHE_DIR
    )
    print("Summarizing text...")
    # Limiting the text length for the summarizer
    max_chunk_length = 1024
    if len(text) > max_chunk_length:
        text = text[:max_chunk_length]
        
    summary = summarizer_pipeline(text, max_length=150, min_length=30, do_sample=False)[0]
    print("Summarization complete.")
    return summary['summary_text']

def process_audio(audio_path):
    """
    Main processing pipeline for an audio file.
    """
    # Step 1: Transcribe audio
    transcription, language = transcribe_audio(audio_path)
    
    # Step 2: Translate text to English
    if language != "en":
        translated_text = translate_text(transcription, language)
    else:
        translated_text = transcription # No translation needed
        
    # Step 3: Analyze sentiment of the translated text
    sentiment_label, sentiment_score = analyze_sentiment(translated_text)
    
    # Step 4: Summarize the translated text
    summary = summarize_text(translated_text)
    
    return {
        "transcription": transcription,
        "language": language,
        "translated_text": translated_text,
        "sentiment": {
            "label": sentiment_label,
            "score": sentiment_score
        },
        "summary": summary
    }

if __name__ == '__main__':
    # This is for testing the module directly.
    # You would need an audio file named 'test_audio.mp3' in the same directory.
    # Create a dummy audio file for testing if it doesn't exist.
    if not os.path.exists("test_audio.mp3"):
        print("Creating a dummy audio file for testing.")
        # This is a placeholder. For real testing, use a proper audio file.
        with open("test_audio.mp3", "w") as f:
            f.write("This is a dummy file.")

    # Example usage:
    audio_file = "test_audio.mp3"
    if os.path.exists(audio_file):
        try:
            insights = process_audio(audio_file)
            print("\n--- Insights ---")
            print(f"Original Transcription: {insights['transcription']}")
            print(f"Detected Language: {insights['language']}")
            print(f"Translated Text: {insights['translated_text']}")
            print(f"Sentiment: {insights['sentiment']['label']} (Score: {insights['sentiment']['score']:.4f})")
            print(f"Summary: {insights['summary']}")
            print("-----------------")
        except Exception as e:
            print(f"An error occurred during processing: {e}")
    else:
        print(f"Test audio file not found: {audio_file}")

