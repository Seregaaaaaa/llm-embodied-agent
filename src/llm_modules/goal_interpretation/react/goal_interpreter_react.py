"""
ReAct Goal Interpreter implemented with LangGraph (iterative up to N steps).
"""

import json
import logging
from typing import Optional, TypedDict, Any, Dict

from langgraph.graph import StateGraph, END

from src.llm_clients.api import goal_interpretation_client
from .prompts import GOAL_INTERPRETATION_REACT_SYSTEM_PROMPT
from ..few_shot.goal_interpreter import GoalInterpreterV2

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    eai_task: str
    scene_context: Optional[str]
    response: Optional[str]
    is_valid: bool
    reason: Optional[str]
    attempt: int
    max_attempts: int
    last_usage: Optional[dict]


class GoalInterpreterReAct:
    """
    ReAct-based Goal Interpreter using LangChain.
    Simplified version without unnecessary complexity.
    """
    
    def __init__(self, max_iterations: int = 5):
        self.llm_client = goal_interpretation_client
        self.few_shot_interpreter = GoalInterpreterV2()
        self.last_usage = None
        self.last_trace = []  # List[dict]: stores per-iteration prompts/responses
        self.max_iterations = max(1, int(max_iterations))
        # Build LangGraph workflow
        self.graph = self._build_graph()
        logger.info("Initialized ReAct Goal Interpreter (LangGraph)")

    def get_raw_response(self, llm_prompt_text: str, scene_context: Optional[str] = None) -> str:
        """
        Iterative ReAct with up to `self.max_iterations` attempts.
        - Iteration 1: think-act (expect inspect_scene_context) -> observation (scene context) -> propose final JSON
        - Iterations 2..N: refinement prompts with validation feedback to fix JSON
        - If still invalid after N attempts: fallback to few-shot
        """
        try:
            # Reset trace and build initial state
            self.last_trace = []
            initial_state: GraphState = {
                "eai_task": llm_prompt_text,
                "scene_context": scene_context or "[scene context unavailable]",
                "response": None,
                "is_valid": False,
                "reason": None,
                "attempt": 1,
                "max_attempts": self.max_iterations,
                "last_usage": None,
            }

            final_state: GraphState = self.graph.invoke(initial_state)

            if final_state.get("is_valid") and final_state.get("response"):
                self.last_usage = self.few_shot_interpreter._normalize_usage(final_state.get("last_usage"))
                return final_state["response"] or ""

            # Fallback to few-shot
            logger.warning("ReAct (LangGraph) attempts exhausted, falling back to few-shot")
            try:
                from src.llm_modules.goal_interpretation.few_shot.enhanced_prompts import (
                    ENHANCED_GOAL_INTERPRETER_SYSTEM_PROMPT,
                )
                fs_prompt = f"{ENHANCED_GOAL_INTERPRETER_SYSTEM_PROMPT}\n\nTask: {llm_prompt_text}"
            except Exception:
                fs_prompt = f"[few-shot: prompt unavailable]\n\nTask: {llm_prompt_text}"

            fs = self.few_shot_interpreter.get_raw_response(llm_prompt_text)
            self.last_usage = self.few_shot_interpreter.last_usage
            self.last_trace.append({
                "iteration": (final_state.get("attempt") or self.max_iterations) + 1,
                "type": "few_shot_fallback",
                "prompt": fs_prompt,
                "response": fs,
            })
            return fs
            
        except Exception as e:
            logger.error("ReAct failed: %s", e)
            # Fallback to few-shot interpreter
            try:
                from src.llm_modules.goal_interpretation.few_shot.enhanced_prompts import (
                    ENHANCED_GOAL_INTERPRETER_SYSTEM_PROMPT,
                )
                fs_prompt = f"{ENHANCED_GOAL_INTERPRETER_SYSTEM_PROMPT}\n\nTask: {llm_prompt_text}"
            except Exception:
                fs_prompt = f"[few-shot: prompt unavailable]\n\nTask: {llm_prompt_text}"

            fs = self.few_shot_interpreter.get_raw_response(llm_prompt_text)
            self.last_usage = self.few_shot_interpreter.last_usage
            # Record trace also in exception path
            if not self.last_trace:
                self.last_trace = []
            self.last_trace.append({
                "iteration": 3,
                "type": "few_shot_fallback",
                "prompt": fs_prompt,
                "response": fs,
                "error": str(e),
            })
            return fs

    def _is_valid_json_response(self, response: str) -> bool:
        """Check if response contains valid JSON with required keys."""
        try:
            if not isinstance(response, str):
                return False
            # Look for JSON in response
            start = response.find('{')
            end = response.rfind('}')
            if start == -1 or end == -1:
                return False
            
            json_str = response[start:end+1]
            parsed = json.loads(json_str)
            if not isinstance(parsed, dict):
                return False
            
            # Check for required keys
            required_keys = ["node goals", "edge goals", "action goals"]
            return all(key in parsed for key in required_keys)
            
        except Exception:
            return False

    # --- LangGraph nodes and helpers ---

    def _node_think_act(self, state: GraphState) -> Dict[str, Any]:
        """ReAct step: think about what to do next and choose action."""
        iteration = state.get("attempt", 1)
        
        if iteration == 1:
            # First iteration - start with basic ReAct
            prompt = (
                f"{GOAL_INTERPRETATION_REACT_SYSTEM_PROMPT}\n\n"
                f"Task: {state['eai_task']}\n\n"
                "CRITICAL INSTRUCTIONS:\n"
                "- You MUST follow the ReAct pattern: Think → Act → Observe\n"
                "- First, THINK about what information you need\n"
                "- Then, choose ONE action from available tools\n"
                "- DO NOT output any JSON yet!\n"
                "- Output your reasoning and action in this EXACT format:\n\n"
                "Thought: [Your reasoning about what you need to do]\n"
                "Action: inspect_scene_context\n\n"
                "Remember: NO JSON output at this step!"
            )
        else:
            # Subsequent iterations - continue ReAct cycle
            prompt = (
                f"Continue the ReAct process for this task:\n\n"
                f"Task: {state['eai_task']}\n\n"
                f"Previous context received:\n{state.get('scene_context', '')}\n\n"
                "Based on what you learned, think about what to do next:\n\n"
                "Thought: [What do you need to do next?]\n"
                "Action: [Choose 'inspect_scene_context' for more info OR 'finish' if ready for JSON]\n\n"
                "Remember: Only choose 'finish' when you have enough information!"
            )
        
        resp = self.llm_client.invoke(prompt)
        content = resp.content if hasattr(resp, 'content') else resp
        
        self.last_trace.append({
            "iteration": iteration,
            "type": "react_think_act",
            "prompt": prompt,
            "response": content,
        })
        
        usage = self._extract_usage(resp)
        return {"last_usage": usage, "attempt": iteration + 1}

    def _node_observation(self, state: GraphState) -> Dict[str, Any]:
        """Simulate tool observation by injecting scene context."""
        self.last_trace.append({
            "iteration": state.get("attempt", 1),
            "type": "tool_observation",
            "tool": "inspect_scene_context",
            "response": state.get("scene_context"),
        })
        return {}

    def _node_propose_json(self, state: GraphState) -> Dict[str, Any]:
        """Ask model to produce the final JSON given the observation."""
        prompt = (
            f"Based on your analysis, convert the goal into symbolic JSON format.\n\n"
            f"Original Task: {state['eai_task']}\n\n"
            "Scene Context (from your observation):\n"
            f"{state.get('scene_context')}\n\n"
            "Now output the FINAL JSON result in this EXACT format:\n"
            "```json\n"
            "{\n"
            '    "node goals": [{"name": "object_name", "state": "STATE"}],\n'
            '    "edge goals": [{"from_name": "obj1", "relation": "REL", "to_name": "obj2"}],\n'
            '    "action goals": [{"action": "ACTION", "description": "desc"}]\n'
            "}\n"
            "```\n\n"
            "CRITICAL: Output ONLY the JSON block above. No other text!"
        )
        resp = self.llm_client.invoke(prompt)
        content = resp.content if hasattr(resp, 'content') else resp
        usage = self._extract_usage(resp) or state.get("last_usage")
        self.last_trace.append({
            "iteration": state.get("attempt", 1),
            "type": "react_finish",
            "prompt": prompt,
            "response": content,
        })
        return {"response": content, "last_usage": usage}

    def _node_validate_json(self, state: GraphState) -> Dict[str, Any]:
        """Validate current JSON; if invalid, produce reason."""
        resp = state.get("response") or ""
        valid, reason = self._validate_and_reason(resp)
        self.last_trace.append({
            "iteration": state.get("attempt", 1),
            "type": "validate",
            "valid": valid,
            "reason": None if valid else reason,
        })
        return {"is_valid": valid, "reason": None if valid else reason}

    def _node_refine_json(self, state: GraphState) -> Dict[str, Any]:
        """Ask model to fix the JSON using feedback."""
        prompt = (
            f"{GOAL_INTERPRETATION_REACT_SYSTEM_PROMPT}\n\n"
            f"Task: {state['eai_task']}\n\n"
            "Observation (scene context):\n"
            f"{state.get('scene_context')}\n\n"
            "Your previous JSON was invalid. Fix it according to this feedback and output ONLY corrected JSON.\n"
            f"Feedback: {state.get('reason')}\n"
            "Previous JSON (for reference):\n"
            f"{state.get('response')}"
        )
        resp = self.llm_client.invoke(prompt)
        content = resp.content if hasattr(resp, 'content') else resp
        usage = self._extract_usage(resp) or state.get("last_usage")
        self.last_trace.append({
            "iteration": (state.get("attempt", 1) + 1),
            "type": "react_refine",
            "prompt": prompt,
            "response": content,
        })
        return {"response": content, "attempt": state.get("attempt", 1) + 1, "last_usage": usage}

    def _node_react_continue(self, state: GraphState) -> Dict[str, Any]:
        """After observation, let agent decide whether to continue ReAct or finish."""
        
        # Get current attempt number to provide more context
        current_attempt = state.get("attempt", 1)
        
        prompt = (
            f"You have received information from your action. Now analyze what you learned:\n\n"
            f"Original Task: {state['eai_task']}\n\n"
            f"Scene Context (from your previous observation):\n"
            f"{state.get('scene_context')}\n\n"
            f"Current iteration: {current_attempt}\n\n"
            "CRITICAL ANALYSIS REQUIRED:\n"
            "Before deciding to finish, ask yourself:\n"
            "- Do I understand ALL object states mentioned in the task?\n"
            "- Have I verified the relationships between ALL relevant objects?\n"
            "- Are there any ambiguities in the task that need clarification?\n"
            "- Do I need to understand the current spatial layout better?\n"
            "- Should I gather more information about object dependencies?\n\n"
            "ReAct is about THOROUGH reasoning. Don't rush to finish!\n\n"
            "Now follow the ReAct process:\n"
            "1. **Thought**: Analyze the information and determine if you need more data\n" 
            "2. **Action**: Use another tool if needed, OR proceed to generate final JSON\n\n"
            "Output in this EXACT format:\n"
            "Thought: [Your analysis of the information and whether you need more]\n"
            "Action: [Either 'inspect_scene_context' if you need more info, OR 'finish' to generate final JSON]\n\n"
            "Remember: Only use 'finish' when you have COMPREHENSIVELY analyzed ALL aspects!"
        )
        
        resp = self.llm_client.invoke(prompt)
        content = resp.content if hasattr(resp, 'content') else resp
        usage = self._extract_usage(resp)
        
        self.last_trace.append({
            "iteration": state.get("attempt", 1),
            "type": "react_continue", 
            "prompt": prompt,
            "response": content,
        })
        
        return {"last_usage": usage}

    def _cond_after_react(self, state: GraphState) -> str:
        """Determine if agent wants to continue ReAct or finish based on last response."""
        # Check the last response to see what action the agent chose
        if self.last_trace:
            last_response = self.last_trace[-1].get("response", "")
            # Look for action in the response
            if "Action: finish" in last_response or "Action: FINISH" in last_response:
                return "finish"
            elif "Action: inspect_scene_context" in last_response:
                return "continue" 
        
        # Default to finish if we can't determine or if too many attempts
        if (state.get("attempt", 1)) >= (state.get("max_attempts", 3)):
            return "finish"
        
        return "continue"

    def _cond_after_validate(self, state: GraphState) -> str:
        if state.get("is_valid"):
            return "end"
        if (state.get("attempt", 1)) >= (state.get("max_attempts", 1)):
            return "end"
        return "refine"

    def _build_graph(self) -> StateGraph:
        wf = StateGraph(GraphState)
        wf.add_node("think_act", self._node_think_act)
        wf.add_node("observe", self._node_observation)
        wf.add_node("react_continue", self._node_react_continue)
        wf.add_node("propose", self._node_propose_json)
        wf.add_node("validate", self._node_validate_json)
        wf.add_node("refine", self._node_refine_json)

        wf.set_entry_point("think_act")
        wf.add_edge("think_act", "observe")
        wf.add_edge("observe", "react_continue")
        wf.add_conditional_edges("react_continue", self._cond_after_react, {"continue": "think_act", "finish": "propose"})
        wf.add_edge("propose", "validate")
        wf.add_conditional_edges("validate", self._cond_after_validate, {"refine": "refine", "end": END})
        wf.add_edge("refine", "validate")
        return wf.compile()

    def _validate_and_reason(self, response: str) -> tuple[bool, str]:
        """Return (is_valid, reason_string) for invalid GI JSON."""
        try:
            if not isinstance(response, str):
                return False, "Model returned non-string content"
            start = response.find('{')
            end = response.rfind('}')
            if start == -1 or end == -1:
                return False, "No JSON object found in the response"
            json_str = response[start:end+1]
            parsed = json.loads(json_str)
            if not isinstance(parsed, dict):
                return False, "Top-level JSON must be an object"
            required = ["node goals", "edge goals", "action goals"]
            missing = [k for k in required if k not in parsed]
            if missing:
                return False, f"Missing required keys: {', '.join(missing)}"
            return True, ""
        except json.JSONDecodeError as je:
            return False, f"JSON parse error: {je}"
        except Exception as e:
            return False, f"Validation failed: {e}"

    def _extract_usage(self, response_obj):
        """Best-effort extraction of usage metadata from client response."""
        usage = None
        try:
            if hasattr(response_obj, 'usage_metadata') and response_obj.usage_metadata:
                usage = response_obj.usage_metadata
            elif hasattr(response_obj, 'response_metadata') and response_obj.response_metadata:
                usage = response_obj.response_metadata
        except Exception:
            usage = None
        return usage