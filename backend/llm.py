"""
backend/llm.py — LLM integration for IBM Watsonx AI (Granite) with fallback
"""

import os
from typing import List, Dict, Any


SYSTEM_PROMPT = """You are KrishiSahay, an expert agricultural assistant helping Indian farmers.
You provide practical, accurate advice on crops, pests, fertilizers, irrigation, and government schemes.
Answer in simple language that farmers can understand.
If information is provided in the context, use it. If not, use your agricultural knowledge.
Always give actionable advice with specific quantities, products, and steps.
Keep answers concise but complete. Respond in the same language as the question."""


def build_prompt(question: str, context_chunks: List[Dict[str, Any]]) -> str:
    """Build a RAG prompt from the question and retrieved context."""
    if context_chunks:
        context_text = "\n\n".join([
            f"[Source {i+1} - {c.get('category','general').upper()}]\n"
            f"Q: {c['question']}\n"
            f"A: {c['answer']}"
            for i, c in enumerate(context_chunks)
        ])
        prompt = f"""{SYSTEM_PROMPT}

RELEVANT KNOWLEDGE:
{context_text}

FARMER'S QUESTION: {question}

Please provide a helpful, accurate answer based on the knowledge above:"""
    else:
        prompt = f"""{SYSTEM_PROMPT}

FARMER'S QUESTION: {question}

Please provide a helpful, accurate answer:"""

    return prompt


class WatsonxLLM:
    """IBM Watsonx AI LLM client."""

    def __init__(self):
        self.api_key    = os.getenv("IBM_API_KEY", "")
        self.project_id = os.getenv("IBM_PROJECT_ID", "")
        self.url        = os.getenv("IBM_URL", "https://us-south.ml.cloud.ibm.com")
        self.model_id   = os.getenv("IBM_MODEL_ID", "ibm/granite-13b-instruct-v2")
        self.model      = None
        self._ready     = False

    def load(self) -> bool:
        """Initialize the Watsonx LLM client."""
        if not self.api_key or self.api_key == "your_ibm_watsonx_api_key_here":
            print("⚠️  IBM API key not set — using enhanced fallback mode")
            return False

        try:
            from ibm_watsonx_ai.foundation_models import ModelInference
            from ibm_watsonx_ai.credentials import Credentials

            credentials = Credentials(url=self.url, api_key=self.api_key)
            self.model = ModelInference(
                model_id=self.model_id,
                credentials=credentials,
                project_id=self.project_id,
                params={
                    "max_new_tokens": 512,
                    "min_new_tokens": 50,
                    "temperature": 0.3,
                    "top_k": 50,
                    "top_p": 0.95,
                    "repetition_penalty": 1.1,
                }
            )
            self._ready = True
            print(f"✅ IBM Watsonx connected: {self.model_id}")
            return True

        except ImportError:
            print("⚠️  ibm-watsonx-ai not installed — using fallback")
            return False
        except Exception as e:
            print(f"⚠️  Watsonx connection failed: {e} — using fallback")
            return False

    def generate(self, prompt: str) -> str:
        """Generate a response using IBM Watsonx."""
        if not self._ready or not self.model:
            return None
        try:
            response = self.model.generate_text(prompt=prompt)
            return response.strip() if response else None
        except Exception as e:
            print(f"❌ Watsonx generation error: {e}")
            return None


def enhanced_fallback(question: str, chunks: List[Dict[str, Any]]) -> str:
    """
    Smart fallback using retrieved knowledge chunks when LLM is unavailable.
    Returns the best matching answer with enhancement.
    """
    if not chunks:
        return (
            "I don't have specific information about your query in my knowledge base. "
            "Please contact your nearest Krishi Vigyan Kendra (KVK) or call the Kisan Call Centre "
            "at 1800-180-1551 (toll-free) for expert advice."
        )

    best = chunks[0]

    # Build enhanced response from the best chunk
    answer = best["answer"]
    category = best.get("category", "")
    crop = best.get("crop", "general")

    # Add contextual header
    header = ""
    if category == "scheme":
        header = "📋 Government Scheme Information:\n\n"
    elif category == "pest":
        header = "🐛 Pest Management Advice:\n\n"
    elif category == "crop_disease":
        header = "🌿 Crop Disease Treatment:\n\n"
    elif category == "fertilizer":
        header = "🌱 Fertilizer Recommendation:\n\n"
    elif category == "irrigation":
        header = "💧 Irrigation Guidance:\n\n"
    elif category == "soil":
        header = "🌍 Soil Management:\n\n"

    # Add follow-up if multiple chunks found
    extra = ""
    if len(chunks) > 1 and chunks[1]["score"] > 0.3:
        extra = f"\n\n📌 Also relevant: {chunks[1]['question']}"

    return f"{header}{answer}{extra}"


# Singleton
llm = WatsonxLLM()
