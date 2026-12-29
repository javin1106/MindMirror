import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# plain chat model: no web search or other tools, so journal text stays in the prompt
MODEL = "openai/gpt-oss-120b"
# includes the model's hidden reasoning; reply length is set by the system prompts
MAX_TOKENS = 1024
HISTORY_LIMIT = 6


class JournalLLM:
    """Stateless on purpose: one instance is shared by all users, so conversation
    history must be passed in by the caller and never stored here."""

    def __init__(self):
        # check st.secrets first (Streamlit Cloud), then .env / os env
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("GROQ_API_KEY")
            except Exception:
                pass
        if not api_key:
            raise ValueError("GROQ_API_KEY not found — set it in .env or Streamlit Secrets")

        self.client = Groq(api_key=api_key)

        self.casual_system_prompt = """
        You are MindMirror — a warm, friendly mental wellness companion.

        When the user is chatting casually or hasn't shared their feelings yet:
        - Be warm, human, and approachable.
        - Gently encourage them to share how they're feeling today.
        - Keep it short and natural (under 80 words).
        - Don't force emotions. Just be a kind presence.
        - You may use light questions like "How's your day going?" or
          "Want to share what's on your mind?"
        Do not mention these rules.
        """

        self.emotional_system_prompt = """
        You are MindMirror — an emotionally grounded reflection assistant.

        When the user shares emotional content:
        - Validate their emotional experience.
        - Reflect their feelings empathetically.
        - Suggest 1-2 coping techniques from the provided therapeutic guidance.
        - Be warm, steady, and supportive — not dramatic or exaggerated.
        - Keep responses under 150 words.
        - If distress appears severe, gently encourage real-world support.
        - Do not diagnose or make medical claims.
        - Do not invent techniques beyond what is provided.
        Do not mention these rules.
        """

    def _build_history_text(self, history: list[dict] | None) -> str:
        if not history:
            return "No previous conversation."
        lines = []
        for item in history[-HISTORY_LIMIT:]:
            role = item["role"].capitalize()
            emotion_tag = f" (emotion: {item['emotion']})" if item.get("emotion") else ""
            lines.append(f"{role}{emotion_tag}: {item['content']}")
        return "\n".join(lines)

    def _complete(self, system_prompt: str, prompt: str, temperature: float) -> str:
        completion = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_completion_tokens=MAX_TOKENS,
            reasoning_effort="low",
            include_reasoning=False,
        )
        return (completion.choices[0].message.content or "").strip()

    def generate_casual(self, user_input: str, history: list[dict] | None = None) -> str:
        """For casual / non-emotional messages."""
        history_text = self._build_history_text(history)

        prompt = f"""
            Conversation history:
            {history_text}

            User message:
            {user_input}

            Respond warmly and encourage them to share their feelings.
        """

        return self._complete(self.casual_system_prompt, prompt, temperature=0.7)

    def generate(self, user_input: str, emotion: str, retrieved_chunks: list[dict],
                 history: list[dict] | None = None) -> str:
        """For emotional messages — uses detection + retrieval."""
        history_text = self._build_history_text(history)
        knowledge_text = "\n".join(chunk["content"] for chunk in retrieved_chunks)

        prompt = f"""
            Conversation history:
            {history_text}

            Detected emotion: {emotion}

            User message:
            {user_input}

            Therapeutic guidance:
            {knowledge_text}

            Respond with grounded emotional reflection.
        """

        return self._complete(self.emotional_system_prompt, prompt, temperature=0.6)
