# src/config.py
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):

    PROJECT_ROOT: Path = Path(__file__).parent.parent.resolve()
    

    PROMPTS_DIR: Path = PROJECT_ROOT / "data"
    RESULTS_DIR: Path = PROJECT_ROOT / "results"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"


    LLM_BASE_URI: str = "http://localhost:1234/v1"
    LLM_BASE_URL: str = "http://localhost:1234/v1"  
    REASONING_LLM_BASE_URI: str = "http://localhost:1234/v1"  
    LLM_API_KEY: str = "not-needed"
    LLM_MODEL: str = "llama-3.1-8b-instruct"  
    LLM_TEMPERATURE: float = 0.3
    LLM_MAX_TOKENS: int = 4096
    

    MODEL_NAME: str = "llama-3.1-8b-instruct"
    REASONING_MODEL_NAME: str = "llama-3.1-8b-instruct"
    

    GOAL_INTERPRETATION_TEMPERATURE: float = 0.3
    GOAL_INTERPRETATION_MAX_TOKENS: int = 4096

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", 
        env_file_encoding='utf-8', 
        extra='ignore'
    )

settings = Settings()