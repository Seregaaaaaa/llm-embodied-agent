"""
Subgoal Decomposition Module

This module provides functionality for breaking down high-level goals into 
logically ordered sequences of intermediate states (subgoals) using LLMs.

The module contains:
- prompts.py: System prompts for LLM interaction
- subgoal_decomposer.py: Main SubgoalDecomposer class
"""

from .subgoal_decomposer import SubgoalDecomposer
from .prompts import SUBGOAL_DECOMPOSITION_SYSTEM_PROMPT

__all__ = ["SubgoalDecomposer", "SUBGOAL_DECOMPOSITION_SYSTEM_PROMPT"]