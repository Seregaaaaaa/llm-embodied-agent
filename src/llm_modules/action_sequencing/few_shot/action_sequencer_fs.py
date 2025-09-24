# src/llm_modules/action_sequencing/few_shot/action_sequencer_fs.py

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import re

from src.config import settings
from .prompts import ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT
from src.schemas.action_sequencing_schemas import ActionSequenceLLMOutput, ActionStep
from src.llm_modules.action_sequencing.actions import ACTIONS as VALID_ACTIONS

class ActionSequencerFewShot:
    """
    Implements the Few-Shot Prompting method for Action Sequencing.
    It constructs a detailed prompt and returns the raw LLM-generated action sequence.
    """
    def __init__(self):
        """Initializes the LangChain chain for the Few-Shot sequencer."""
        # Create specialized client for action sequencing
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
            ("system", ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT),
            ("human", "{prompt}")
        ])
        self.prompt_template = prompt_template
        
        # Keep chain for backward compatibility (not used for tracing/usage)
        self.chain = (
            {"prompt": RunnablePassthrough()} 
            | prompt_template 
            | self.client 
            | StrOutputParser()
        )
        print("✅ ActionSequencerFewShot initialized.")
        
        # Exposed telemetry
        self.last_usage = None
        self.last_trace = []

    def clean_llm_response(self, response: str, scene_context: str = "") -> str:
        """
        Robustly cleans the LLM response. It finds either a JSON array `[...]` or
        a JSON object `{...}`, parses it, and normalizes it into the canonical
        JSON array format required by eai-eval, wrapped in markdown.
        Also adds missing object IDs based on scene context.
        """
        import json
        from collections import OrderedDict

        cleaned_str = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
        cleaned_str = re.sub(r'```json\s*|\s*```', '', cleaned_str)

        # Prioritize finding a JSON array `[...]` as it's the target format.
        # Fallback to finding a JSON object `{...}` for compatibility.
        list_match = re.search(r"\[.*\]", cleaned_str, flags=re.DOTALL)
        json_str_to_parse = None
        
        if list_match:
            json_str_to_parse = list_match.group(0)
        else:
            obj_match = re.search(r"\{.*\}", cleaned_str, flags=re.DOTALL)
            if obj_match:
                json_str_to_parse = obj_match.group(0)

        if not json_str_to_parse:
            return f"```json\n{{\"error\": \"No valid JSON object or array found in LLM output\"}}\n```"

        try:
            # Use OrderedDict to respect the action sequence from the LLM
            data = json.loads(json_str_to_parse, object_pairs_hook=OrderedDict)
            
            # --- NORMALIZATION LOGIC ---
            # The final output MUST ALWAYS be a list of single-key dictionaries.
            if isinstance(data, dict):
                # The LLM produced a single object; convert it to the correct list format.
                final_list = [{k: v} for k, v in data.items()]
            elif isinstance(data, list):
                # The LLM produced a list; assume it's in the correct format.
                final_list = data
            else:
                raise ValueError("Parsed JSON is neither a dictionary nor a list.")

            # --- OBJECT ID POST-PROCESSING ---
            # Extract object IDs from scene context for automatic completion
            object_id_map = self._extract_object_ids(scene_context)
            final_list = self._add_missing_object_ids(final_list, object_id_map)

        except (json.JSONDecodeError, ValueError) as e:
            safe_extract = json_str_to_parse.replace('"', '\\"').replace('\n', ' ')
            return f"```json\n{{\"error\": \"Failed to parse JSON: {e}\", \"raw_extract\": \"{safe_extract}\"}}\n```"

        final_json_str = json.dumps(final_list, indent=2)
        return f"```json\n{final_json_str}\n```"

    def _extract_object_ids(self, scene_context: str) -> dict:
        """Extract object name to ID mapping from scene context."""
        object_id_map = {}
        # Look for patterns like "washing_machine, id: 1001" or "washing_machine (1001)"
        patterns = [
            r'(\w+),\s*id:\s*(\d+)',  # "washing_machine, id: 1001"
            r'<(\w+)>\s*\((\d+)\)',   # "<washing_machine> (1001)"
            r'(\w+)\s*\((\d+)\)',     # "washing_machine (1001)"
            r'(\w+)\.(\d+)',          # "washing_machine.1001"
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, scene_context)
            for name, obj_id in matches:
                object_id_map[name.lower()] = str(obj_id)
        
        return object_id_map

    def _add_missing_object_ids(self, actions_list: list, object_id_map: dict) -> list:
        """Add missing object IDs to action parameters."""
        for action_dict in actions_list:
            for action_name, params in action_dict.items():
                if isinstance(params, list):
                    # Process parameters to add missing IDs
                    new_params = []
                    i = 0
                    while i < len(params):
                        param = str(params[i])
                        # If this looks like an object name without an ID following it
                        if (i + 1 >= len(params) or not str(params[i + 1]).isdigit()):
                            # Try to find the ID for this object
                            obj_id = object_id_map.get(param.lower())
                            if obj_id:
                                new_params.extend([param, obj_id])
                                print(f"  🔧 Added missing ID: {param} -> {obj_id}")
                            else:
                                new_params.append(param)
                        else:
                            # Already has ID, keep as is
                            new_params.append(param)
                        i += 1
                    
                    action_dict[action_name] = new_params
        
        return actions_list

    def get_raw_response(self, llm_prompt_text: str) -> str:
        """
        Invokes the LLM to get the action sequence for a given task prompt.

        Args:
            llm_prompt_text: The task-specific prompt from eai-eval.

        Returns:
            The cleaned JSON string output from the LLM.
        """
        print("  🤖 Sending prompt to LLM for action sequencing (Few-Shot)...")
        # Reset trace
        self.last_trace = []
        # Build chat messages and call client directly to allow usage capture
        try:
            # Construct messages manually to avoid issues with prompt templating containing backticks
            messages = [
                {"role": "system", "content": ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT},
                {"role": "user", "content": llm_prompt_text},
            ]
            ai_msg = self.client.invoke(messages)
        except Exception as e:
            # Record trace and return a controlled error payload wrapped in markdown
            err_text = str(e)
            self.last_trace.append({
                "iteration": 0,
                "type": "few_shot",
                "prompt": {
                    "system": ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT,
                    "human": llm_prompt_text,
                },
                "raw_response": None,
                "error": err_text,
            })
            import json as _json
            safe = err_text.replace('"', '\\"').replace('\n', '\\n')
            return f"```json\n{{\"error\": \"Failed to call LLM: {safe}\"}}\n```"

        # Capture usage if available
        usage = None
        try:
            if hasattr(ai_msg, 'usage_metadata') and ai_msg.usage_metadata:
                usage = ai_msg.usage_metadata
            elif hasattr(ai_msg, 'response_metadata') and ai_msg.response_metadata:
                usage = ai_msg.response_metadata
        except Exception:
            usage = None
        # Normalize: best-effort, keep as-is (no shared normalizer here)
        self.last_usage = usage

        raw_text = ai_msg.content if hasattr(ai_msg, 'content') else str(ai_msg)
        cleaned_response = self.clean_llm_response(raw_text, llm_prompt_text)

        # Trace
        self.last_trace.append({
            "iteration": 1,
            "type": "few_shot",
            "prompt": {
                "system": ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT,
                "human": llm_prompt_text,
            },
            "raw_response": raw_text,
            "response": cleaned_response,
        })
        print(f"  📥 Received raw response (length: {len(raw_text)}) -> cleaned (length: {len(cleaned_response)}).")
        return cleaned_response