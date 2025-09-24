# src/llm_modules/subgoal_decomposition/subgoal_decomposer.py

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Import from new consolidated config
from src.config import settings
from .prompts import SUBGOAL_DECOMPOSITION_SYSTEM_PROMPT

class SubgoalDecomposer:
    """
    LLM-based module to decompose a high-level goal into a sequence of subgoals.
    This class takes a user prompt, combines it with a powerful system prompt,
    and returns the raw string output from the LLM.
    """
    def __init__(self):
        """Initializes the LangChain chain for subgoal decomposition."""
        # Create specialized client for subgoal decomposition
        self.client = ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            temperature=settings.LLM_TEMPERATURE,
            base_url=settings.LLM_BASE_URI,
            model_name=settings.MODEL_NAME,
            max_tokens=settings.LLM_MAX_TOKENS,
            request_timeout=300,  # 5 minute timeout
            frequency_penalty=0.1  # Small penalty against repetitions
        )
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", SUBGOAL_DECOMPOSITION_SYSTEM_PROMPT),
            ("human", "{prompt}")
        ])
        
        self.chain = (
            {"prompt": RunnablePassthrough()} 
            | prompt_template 
            | self.client 
            | StrOutputParser()
        )
        print("✅ SubgoalDecomposer initialized.")
        # Will be populated per call with prompt/response trace
        self.last_trace = []

    def clean_llm_response(self, raw_response: str) -> str:
        """
        Clean the LLM response by removing <think> tags and other unwanted content.
        
        Args:
            raw_response: The raw response from the LLM
            
        Returns:
            Cleaned response suitable for eai-eval
        """
        import re
        
        # Remove <think>...</think> blocks
        cleaned = re.sub(r'<think>.*?</think>', '', raw_response, flags=re.DOTALL)
        
        # Remove extra whitespace at the beginning and end
        cleaned = cleaned.strip()
        
        return cleaned

    def get_raw_response(self, llm_prompt_text: str) -> str:
        """
        Invokes the LLM chain with the provided prompt text.

        Args:
            llm_prompt_text: The full prompt containing initial/goal states for a task.

        Returns:
            A cleaned string response from the LLM, intended to be a JSON object in a markdown block.
        """
        print("  🤖 Sending prompt to LLM for subgoal decomposition...")
        # Reset trace for call
        self.last_trace = []
        raw_response = self.chain.invoke(llm_prompt_text)
        cleaned_response = self.clean_llm_response(raw_response)
        # Record trace
        self.last_trace.append({
            "iteration": 1,
            "type": "subgoal_decomposition",
            "prompt": llm_prompt_text,
            "response": cleaned_response,
            "raw_response": raw_response,
        })
        print(f"  📥 Received raw response (length: {len(raw_response)}) -> cleaned (length: {len(cleaned_response)}).")
        return cleaned_response