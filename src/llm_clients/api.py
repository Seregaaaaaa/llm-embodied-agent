import os

from langchain_openai import ChatOpenAI

try:
    from ..config import settings
    LLM_BASE_URI = settings.LLM_BASE_URI
    REASONING_LLM_BASE_URI = settings.REASONING_LLM_BASE_URI
    MODEL_NAME = settings.MODEL_NAME
    REASONING_MODEL_NAME = settings.REASONING_MODEL_NAME
    GOAL_INTERPRETATION_TEMPERATURE = settings.GOAL_INTERPRETATION_TEMPERATURE
    GOAL_INTERPRETATION_MAX_TOKENS = settings.GOAL_INTERPRETATION_MAX_TOKENS
except ImportError:
    from src.config import settings
    LLM_BASE_URI = settings.LLM_BASE_URI
    REASONING_LLM_BASE_URI = settings.REASONING_LLM_BASE_URI
    MODEL_NAME = settings.MODEL_NAME
    REASONING_MODEL_NAME = settings.REASONING_MODEL_NAME
    GOAL_INTERPRETATION_TEMPERATURE = settings.GOAL_INTERPRETATION_TEMPERATURE
    GOAL_INTERPRETATION_MAX_TOKENS = settings.GOAL_INTERPRETATION_MAX_TOKENS


API_KEY = 'EMPTY'

# noinspection PyArgumentList
client = ChatOpenAI(api_key=API_KEY, temperature=.0, base_url=LLM_BASE_URI, model_name=MODEL_NAME)

# noinspection PyArgumentList
short_client = ChatOpenAI(api_key=API_KEY, temperature=.0, base_url=LLM_BASE_URI, model_name=MODEL_NAME,
                          max_tokens=2048, frequency_penalty=1)

# noinspection PyArgumentList
hot_client = ChatOpenAI(api_key=API_KEY, temperature=.5, base_url=LLM_BASE_URI, model_name=MODEL_NAME,
                        frequency_penalty=.4)

# noinspection PyArgumentList
reasoning_client = ChatOpenAI(api_key=API_KEY, temperature=.0, base_url=REASONING_LLM_BASE_URI,
                              model_name=REASONING_MODEL_NAME, max_tokens=16384, frequency_penalty=1,
                              reasoning_effort='low')

# Специализированный клиент для goal interpretation с настраиваемой температурой и тайм-аутом
# noinspection PyArgumentList
goal_interpretation_client = ChatOpenAI(
    api_key=API_KEY, 
    temperature=GOAL_INTERPRETATION_TEMPERATURE, 
    base_url=LLM_BASE_URI, 
    model_name=MODEL_NAME,
    max_tokens=GOAL_INTERPRETATION_MAX_TOKENS,
    request_timeout=300,  # 5 минут тайм-аут
    frequency_penalty=0.1  # Небольшой penalty против повторений
)


class LLMClient:
    """
    Универсальный клиент для работы с LLM API.
    Обертка над ChatOpenAI для удобства использования.
    """
    
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", temperature: float = 0.3):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        
        # noinspection PyArgumentList
        self.client = ChatOpenAI(
            api_key=api_key,
            temperature=temperature,
            base_url=base_url,
            model_name=model,
            max_tokens=4096,
            request_timeout=300
        )
    
    def generate(self, messages: list, system_message: str = None) -> str:
        """
        Генерирует ответ на основе списка сообщений.
        
        Args:
            messages: Список сообщений для диалога
            system_message: Системное сообщение (опционально)
        
        Returns:
            Сгенерированный ответ
        """
        try:
            import requests
            
            # Формируем полный список сообщений для OpenAI API
            api_messages = []
            
            if system_message:
                api_messages.append({"role": "system", "content": system_message})
            
            # Добавляем остальные сообщения
            for msg in messages:
                if isinstance(msg, str):
                    api_messages.append({"role": "user", "content": msg})
                elif hasattr(msg, 'role') and hasattr(msg, 'content'):
                    api_messages.append({"role": msg.role, "content": msg.content})
                else:
                    # Предполагаем что это строка
                    api_messages.append({"role": "user", "content": str(msg)})
            
            # Делаем прямой запрос к API
            payload = {
                "model": self.model,
                "messages": api_messages,
                "temperature": self.temperature,
                "max_tokens": 4096
            }
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=300
            )
            
            response.raise_for_status()
            result = response.json()
            
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            else:
                raise RuntimeError("Неожиданный формат ответа от API")
            
        except Exception as e:
            raise RuntimeError(f"Ошибка генерации LLM: {e}")
