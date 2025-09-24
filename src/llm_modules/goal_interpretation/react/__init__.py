"""
ReAct (Reasoning + Acting) approach for Goal Interpretation.

This module implements the ReAct framework where the agent iteratively uses
tools to inspect and reason about the task before producing the final output.
"""

from .goal_interpreter_react import GoalInterpreterReAct
from .prompts import GOAL_INTERPRETATION_REACT_SYSTEM_PROMPT

__all__ = ["GoalInterpreterReAct", "GOAL_INTERPRETATION_REACT_SYSTEM_PROMPT"]