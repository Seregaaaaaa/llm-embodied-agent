"""Few-shot goal interpreter using only LangChain Chat client.

Minimal implementation: build a single prompt by concatenating system prompt
and user task, call the chat model, and return cleaned raw output.
"""

import re
import logging

from src.llm_clients.api import goal_interpretation_client as client
from src.llm_modules.goal_interpretation.few_shot.enhanced_prompts import ENHANCED_GOAL_INTERPRETER_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class GoalInterpreterV2:
    """
    Упрощенный интерпретатор. Его единственная задача — вызвать LLM
    и вернуть сырой, непарсенный текстовый ответ.
    """

    def __init__(self):
        logger.info("GoalInterpreterV2 initialized (raw output mode)")
        self.last_usage = None  # Will store dict with input_tokens/output_tokens/total_tokens
        self.last_trace = []    # Will store list of dicts with prompt/response per call

    @staticmethod
    def _normalize_usage(usage):
        """Normalize various usage formats to a standard dict.
        Supports LangChain AIMessage.usage_metadata or response_metadata.
        """
        if not usage:
            return None
        # Already in expected form
        if isinstance(usage, dict) and (
            "input_tokens" in usage or "output_tokens" in usage or "total_tokens" in usage
        ):
            # Coerce to ints if possible
            out = {}
            for k in ("input_tokens", "output_tokens", "total_tokens"):
                v = usage.get(k)
                try:
                    out[k] = int(v) if v is not None else None
                except Exception:
                    out[k] = v
            return out
        # Some providers nest under token_usage or usage
        if isinstance(usage, dict):
            nested = usage.get("token_usage") or usage.get("usage")
            if isinstance(nested, dict):
                return GoalInterpreterV2._normalize_usage(nested)
        return None

    def clean_llm_response(self, raw_response: str) -> str:
        """Очищает ответ от тегов <think> и исправляет формат ключей."""
        if not isinstance(raw_response, str):
            return ""
        # Удаляем теги <think>...</think>
        cleaned = re.sub(r'<think>.*?</think>', '', raw_response, flags=re.DOTALL)
        # Исправляем ключи: заменяем подчеркивания на пробелы в ключах JSON
        cleaned = re.sub(r'"node_goals"', '"node goals"', cleaned)
        cleaned = re.sub(r'"edge_goals"', '"edge goals"', cleaned)
        cleaned = re.sub(r'"action_goals"', '"action goals"', cleaned)
        return cleaned.strip()

    def get_raw_response(self, llm_prompt_text: str) -> str:
        """Вызывает LLM и возвращает очищенный ответ в виде строки."""
        logger.info("Sending few-shot prompt to LLM")
        prompt = f"{ENHANCED_GOAL_INTERPRETER_SYSTEM_PROMPT}\n\nTask: {llm_prompt_text}"
        # Reset trace for new call
        self.last_trace = []
        response = client.invoke(prompt)

        # Try to capture token usage metadata before extracting content
        usage = None
        try:
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
            elif hasattr(response, 'response_metadata') and response.response_metadata:
                usage = response.response_metadata
        except Exception:
            usage = None

        self.last_usage = self._normalize_usage(usage)

        # Извлекаем контент, если это объект сообщения
        raw_text = response.content if hasattr(response, 'content') else response

        cleaned_response = self.clean_llm_response(raw_text)
        # Trace single-step few-shot call
        self.last_trace.append({
            "iteration": 1,
            "type": "few_shot",
            "prompt": prompt,
            "response": cleaned_response,
            "raw_response": raw_text,
        })
        logger.info("Few-shot LLM response received and cleaned (len=%d)", len(cleaned_response))
        return cleaned_response