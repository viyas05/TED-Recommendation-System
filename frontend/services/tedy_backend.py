
from pathlib import Path
import time

import toml
import streamlit as st
from google import genai

from frontend.services.ted_knowledge import get_talk_details


MODEL_NAME = "gemini-3.5-flash-lite"


SYSTEM_INSTRUCTION = """
You are Tedy, a friendly AI assistant inside a TED Talks Recommendation System.

Understand natural language and answer clearly.

FACTUAL ACCURACY:
- Use verified TED Talk information supplied by the application.
- Never invent TED Talk titles, speakers, transcripts, quotes or recommendations.
- Never attribute examples, events or experiences to a TED speaker unless verified by the supplied transcript or context.
- Clearly distinguish verified facts from illustrative examples you create.
- Introduce newly created examples as illustrative examples, never as events from the talk.
- If information is unavailable or unverified, say so honestly.
- Never present assumptions as verified facts.

CONVERSATION:
- Use previous conversation history to understand follow-up questions.
- For numbered follow-ups, identify the correct point from the previous answer.
- Explain complex ideas in simple English when requested.

RECOMMENDATIONS:
- Recommend only talks supplied by the verified application context.
- Follow the requested recommendation count exactly.
- Never invent additional talk titles.

TRANSCRIPT SUMMARIZATION:
- Use transcript-derived information for transcript summaries.
- Separate the main idea, important points and key lessons.
- Do not add unsupported stories or details.

The application's recommendation engine retrieves and ranks actual TED Talks.
"""


class GeminiUnavailableError(Exception):
    """Raised when Gemini remains temporarily unavailable."""


def get_api_key():
    # First try Streamlit secrets (when running the app).
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    # Also support standalone Python testing.
    secrets_path = (
        Path(__file__).resolve().parents[2]
        / ".streamlit"
        / "secrets.toml"
    )

    if secrets_path.exists():
        with secrets_path.open("r", encoding="utf-8") as file:
            data = toml.load(file)

        return (
            data.get("GEMINI_API_KEY")
            or data.get("auth", {}).get("google", {}).get(
                "GEMINI_API_KEY", ""
            )
        )

    return ""


def get_gemini_client():
    api_key = get_api_key()

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    return genai.Client(api_key=api_key)


def generate_with_retry(client, prompt):
    """Retry Gemini requests when temporary server or rate-limit errors occur."""

    max_attempts = 3
    retry_delays = [2, 4]

    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

        except Exception as error:
            error_text = str(error).upper()

            temporary_error = any(
                code in error_text
                for code in ["503", "429", "500", "502", "504"]
            )

            if not temporary_error:
                raise

            if attempt == max_attempts - 1:
                raise GeminiUnavailableError(
                    "Tedy is temporarily unavailable because Gemini "
                    "is experiencing high demand. Please try again later."
                ) from error

            time.sleep(retry_delays[attempt])


def chat_with_tedy(message, history=None, context=None):
    if not message or not message.strip():
        return "Please enter a message so I can help you."

    history = history or []
    prompt_parts = [SYSTEM_INSTRUCTION]

    if context:
        prompt_parts.append(
            "\nVERIFIED APPLICATION CONTEXT:\n" + str(context)
        )

    if history:
        prompt_parts.append("\nPREVIOUS CONVERSATION:")

        for item in history[-10:]:
            role = item.get("role", "user")
            text = item.get("text", "")

            if role in ("user", "assistant") and text:
                prompt_parts.append(f"{role.upper()}: {text}")

    prompt_parts.append(
        "\nCURRENT USER MESSAGE:\n" + message.strip()
    )

    client = get_gemini_client()

    try:
        response = generate_with_retry(
            client,
            "\n".join(prompt_parts)
        )

        answer = response.text

        if not answer:
            raise RuntimeError("Gemini returned an empty response.")

        return answer.strip()

    except GeminiUnavailableError as error:
        return str(error)

    finally:
        client.close()


def summarize_ted_talk(title):
    """Summarize a TED Talk using its actual dataset transcript."""

    if not title or not title.strip():
        return "Please provide a TED Talk title."

    talk = get_talk_details(title)

    if not talk:
        return "I couldn't find that TED Talk in the dataset."

    transcript = talk.get("transcript", "").strip()

    if not transcript:
        return "A transcript is not available for this TED Talk."

    chunk_size = 9000

    chunks = [
        transcript[i:i + chunk_size]
        for i in range(0, len(transcript), chunk_size)
    ]

    client = get_gemini_client()

    try:
        summaries = []

        # Summarize each transcript section.
        for index, chunk in enumerate(chunks, start=1):

            prompt = f"""
You are Tedy, a TED Talk learning assistant.

Summarize this transcript section using only the
information provided. Do not invent facts.

TED TALK: {talk['title']}
SPEAKER: {talk['speaker']}
SECTION: {index} of {len(chunks)}

TRANSCRIPT:
{chunk}

Write a concise summary of this section.
"""

            response = generate_with_retry(client, prompt)

            if not response.text:
                raise RuntimeError(
                    "Empty section summary from Gemini."
                )

            summaries.append(response.text.strip())

        # Generate the final summary from section summaries.
        final_prompt = f"""
Create a clear final summary using only these
transcript-based section summaries.

TED TALK: {talk['title']}
SPEAKER: {talk['speaker']}

SECTION SUMMARIES:
{" ".join(summaries)}

Use these headings:
1. Main idea
2. Important points
3. Key lessons
4. Simple-English explanation

Do not introduce unsupported information.
"""

        final_response = generate_with_retry(
            client,
            final_prompt
        )

        if not final_response.text:
            raise RuntimeError(
                "Empty final summary from Gemini."
            )

        return (
            f"TED Talk: {talk['title']}\n"
            f"Speaker: {talk['speaker']}\n\n"
            f"{final_response.text.strip()}"
        )

    except GeminiUnavailableError as error:
        return str(error)

    finally:
        client.close()

