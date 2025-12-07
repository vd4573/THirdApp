import json
import base64
from io import BytesIO
from pathlib import Path

import streamlit as st
from openai import OpenAI
from PIL import Image

# -----------------------------
# Streamlit page configuration
# -----------------------------
st.set_page_config(
    page_title="Motivational Quote & Poster Generator",
    page_icon="✨",
    layout="centered",
)

st.title("✨ Motivational Quote & Poster Generator")

st.write(
    "Enter **one word** as inspiration and I'll help you create a motivational quote, "
    "translate it, speak it aloud, and turn it into a printable poster."
)

# -----------------------------------
# Helper: get OpenAI client from key
# -----------------------------------
def get_client():
    api_key = st.session_state.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        client = OpenAI(api_key=api_key)
        return client
    except Exception as e:
        st.error(f"Error creating OpenAI client: {e}")
        return None


# -----------------------------------
# Sidebar: API key input (secure-ish)
# -----------------------------------
with st.sidebar:
    st.header("🔑 OpenAI API Key")
    st.write(
        "- Your key is **not** stored on any server by this app.\n"
        "- It only lives in your current browser session."
    )
    api_key_input = st.text_input(
        "Paste your OpenAI API key here",
        type="password",
        help="You can create a key from the OpenAI platform dashboard.",
    )
    if api_key_input:
        st.session_state["OPENAI_API_KEY"] = api_key_input

    st.markdown("---")
    st.caption("Tip: Never share your API key publicly or on-screen.")


if "quote_data" not in st.session_state:
    st.session_state["quote_data"] = None

# -----------------------------------
# User inputs in main area
# -----------------------------------
word = st.text_input(
    "1️⃣ Enter a single inspiration word",
    placeholder="e.g., courage, hope, resilience",
)

language_options = [
    "English (no translation)",
    "Hindi",
    "Spanish",
    "French",
    "German",
    "Japanese",
    "Arabic",
    "Tamil",
    "Bengali",
    "Custom language",
]

selected_language = st.selectbox(
    "2️⃣ Choose a language for translation & poster text",
    language_options,
)

custom_language = ""
if selected_language == "Custom language":
    custom_language = st.text_input(
        "Custom language name",
        placeholder="e.g., Marathi, Gujarati, Turkish, Korean...",
    )

# Decide target language label
if selected_language == "English (no translation)":
    target_language = "English"
    do_translation = False
else:
    do_translation = True
    target_language = (
        custom_language.strip() if selected_language == "Custom language" else selected_language
    )

# -----------------------------------
# OpenAI: Generate quote + explanation + line translations
# -----------------------------------
def generate_quote_and_translation(client, word, target_language, do_translation=True):
    """
    Uses the Responses API to generate:
    - quote
    - explanation in English
    - full translation
    - line-by-line translation
    All returned as JSON so we can parse it easily.
    """
    if not word:
        raise ValueError("Word must not be empty.")

    translation_instruction = (
        f'Translate the quote into "{target_language}" and use that translation in the JSON.'
        if do_translation
        else (
            'Do NOT translate the quote. Use the original quote as "full_translation" '
            'and set "translation_language" to "English".'
        )
    )

    prompt = f"""
You are a motivational quote writer and translator.

1. Create a short, original motivational quote inspired by this word: "{word}".
   - The quote should be **one or two sentences**, not longer.
   - Keep it universal and uplifting.

2. Write a ONE-LINE explanation of its meaning in **English**.

3. {translation_instruction}

4. Break the quote into 1–3 logical "lines" (small segments that would look good
   on separate lines on a poster). For each line, also provide the translation.

Return ONLY valid JSON, with this exact structure (no extra text):

{{
  "quote": "string",
  "explanation_en": "string",
  "translation_language": "string",
  "full_translation": "string",
  "lines": [
    {{
      "original": "string",
      "translated": "string"
    }}
  ]
}}
"""

    response = client.responses.create(
        model="gpt-4o-mini",  # Fast, affordable model suitable for generation & translation
        input=prompt,
        max_output_tokens=600,
    )

    raw_text = response.output_text

    try:
        data = json.loads(raw_text)
    except Exception:
        # Fallback if JSON parsing fails: treat full text as quote
        data = {
            "quote": raw_text.strip(),
            "explanation_en": "",
            "translation_language": "Unknown",
            "full_translation": raw_text.strip(),
            "lines": [{"original": raw_text.strip(), "translated": raw_text.strip()}],
        }

    # Ensure required keys exist
    data.setdefault("quote", "")
    data.setdefault("explanation_en", "")
    data.setdefault("translation_language", target_language if do_translation else "English")
    data.setdefault("full_translation", data.get("quote", ""))
    data.setdefault("lines", [{"original": data["quote"], "translated": data["full_translation"]}])

    return data


# -----------------------------------
# OpenAI: Generate text-to-speech audio
# -----------------------------------
def generate_tts_audio(client, text: str, voice: str = "alloy") -> bytes:
    """
    Uses the Audio API to generate speech (MP3 bytes) from text
    with the gpt-4o-mini-tts model.
    """
    if not text:
        raise ValueError("Text for TTS is empty.")

    # We'll save temporarily to a file, then read it back into memory
    tmp_path = Path("quote_speech.mp3")

    with client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice=voice,
        input=text,
    ) as response:
        response.stream_to_file(tmp_path)

    audio_bytes = tmp_path.read_bytes()
    return audio_bytes


# -----------------------------------
# OpenAI: Generate poster image (PNG bytes)
# -----------------------------------
def generate_poster_image(client, quote_text: str, language: str) -> bytes:
    """
    Uses the Images API with gpt-image-1 to create a poster-style image
    containing the quote text in the chosen language.
    """
    if not quote_text:
        raise ValueError("Quote text for image is empty.")

    prompt = f"""
Design a clean, modern motivational poster in portrait orientation.

- Background: soft gradient or subtle texture, not too busy.
- Typography: clear, high-contrast, easy to read.
- Include the following quote text in {language}, centered on the poster:
\"\"\"{quote_text}\"\"\".
- Make it suitable for printing as a poster.
"""

    img = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        n=1,
        size="1024x1536",      # Portrait high-ish resolution
        quality="high",
        output_format="png",   # Always returns base64 for gpt-image-1
    )

    image_bytes = base64.b64decode(img.data[0].b64_json)
    return image_bytes


# -----------------------------------
# 3️⃣ Generate quote button
# -----------------------------------
if st.button("✨ Generate Quote & Meaning"):
    if not st.session_state.get("OPENAI_API_KEY"):
        st.error("Please paste your OpenAI API key in the sidebar first.")
    elif not word:
        st.warning("Please enter an inspiration word first.")
    else:
        client = get_client()
        if client is None:
            st.stop()

        with st.spinner("Talking to OpenAI and crafting your quote..."):
            try:
                quote_data = generate_quote_and_translation(
                    client,
                    word.strip(),
                    target_language=target_language,
                    do_translation=do_translation,
                )
                st.session_state["quote_data"] = quote_data
            except Exception as e:
                st.error(f"Error generating quote: {e}")

# -----------------------------------
# Display results if we have them
# -----------------------------------
quote_data = st.session_state.get("quote_data")

if quote_data:
    st.markdown("## ✍️ Your Motivational Quote")
    st.markdown(f"> {quote_data['quote']}")

    if quote_data.get("explanation_en"):
        st.markdown("### 💡 Meaning (English)")
        st.write(quote_data["explanation_en"])

    # Translation section
    if do_translation and quote_data.get("full_translation"):
        st.markdown("### 🌍 Translated Quote")
        st.write(f"**Language:** {quote_data.get('translation_language', target_language)}")
        st.markdown(f"> {quote_data['full_translation']}")

        # Line-by-line translation
        st.markdown("#### 🔁 Line-by-line view")
        for i, line in enumerate(quote_data.get("lines", []), start=1):
            with st.expander(f"Line {i}"):
                st.write(f"**Original:** {line.get('original', '')}")
                st.write(f"**Translated:** {line.get('translated', '')}")

    st.markdown("---")

    # -----------------------------------
    # Text to Voice section
    # -----------------------------------
    st.markdown("## 🔊 Text to Voice")

    speech_choice = st.radio(
        "Which version do you want to hear?",
        options=[
            "Original quote (as written)",
            "Translated quote"
            if do_translation and quote_data.get("full_translation")
            else "Original quote only",
        ],
        horizontal=True,
    )

    tts_text = quote_data["quote"]
    if (
        "Translated quote" in speech_choice
        and do_translation
        and quote_data.get("full_translation")
    ):
        tts_text = quote_data["full_translation"]

    if st.button("Generate Voice Audio"):
        if not st.session_state.get("OPENAI_API_KEY"):
            st.error("Please paste your OpenAI API key in the sidebar first.")
        else:
            client = get_client()
            if client is None:
                st.stop()
            with st.spinner("Generating AI voice..."):
                try:
                    audio_bytes = generate_tts_audio(client, tts_text)
                    st.audio(audio_bytes, format="audio/mp3")
                    st.caption(
                        "Note: This is an AI-generated voice, not a human narrator "
                        "(as required by OpenAI's usage policies)."
                    )
                except Exception as e:
                    st.error(f"Error generating audio: {e}")

    st.markdown("---")

    # -----------------------------------
    # Poster generation section
    # -----------------------------------
    st.markdown("## 🖼️ Generate Poster")

    poster_text_option = st.radio(
        "Which text should appear on the poster?",
        options=[
            "Use original quote (English)",
            "Use translated quote"
            if do_translation and quote_data.get("full_translation")
            else "Use original quote only",
        ],
        horizontal=False,
    )

    if (
        "translated" in poster_text_option.lower()
        and do_translation
        and quote_data.get("full_translation")
    ):
        poster_text = quote_data["full_translation"]
        poster_lang = quote_data.get("translation_language", target_language)
    else:
        poster_text = quote_data["quote"]
        poster_lang = "English"

    if st.button("🎨 Create Poster Image"):
        if not st.session_state.get("OPENAI_API_KEY"):
            st.error("Please paste your OpenAI API key in the sidebar first.")
        else:
            client = get_client()
            if client is None:
                st.stop()

            with st.spinner("Generating poster image with OpenAI..."):
                try:
                    img_bytes = generate_poster_image(client, poster_text, poster_lang)

                    # Show the image in the app
                    st.image(img_bytes, caption="Generated poster preview", use_column_width=True)

                    # Prepare PNG download
                    png_data = img_bytes

                    # Prepare PDF download using Pillow
                    image = Image.open(BytesIO(img_bytes)).convert("RGB")
                    pdf_buffer = BytesIO()
                    image.save(pdf_buffer, format="PDF", resolution=300.0)
                    pdf_bytes = pdf_buffer.getvalue()

                    st.markdown("### ⬇️ Download Your Poster")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.download_button(
                            label="Download PNG",
                            data=png_data,
                            file_name="motivational_poster.png",
                            mime="image/png",
                        )
                    with col2:
                        st.download_button(
                            label="Download PDF (Print Ready)",
                            data=pdf_bytes,
                            file_name="motivational_poster.pdf",
                            mime="application/pdf",
                        )

                except Exception as e:
                    st.error(f"Error generating poster image: {e}")
else:
    st.info("👆 Enter a word, choose a language, and click **“Generate Quote & Meaning”** to begin.")
