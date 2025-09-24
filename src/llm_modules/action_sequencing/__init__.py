"""
Action Sequencing Module

This module provides functionality for generating executable action sequences 
for household robots using different methodologies.

Available methods:
- few_shot: Few-Shot Prompting approach
- react: ReAct (Reasoning + Acting) approach (to be implemented)
- llm_p: LLM Planning approach (to be implemented)
"""

# Imports will be available based on what's implemented
try:
    from .few_shot.action_sequencer_fs import ActionSequencerFewShot
    from .few_shot.prompts import ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT
    __all__ = ["ActionSequencerFewShot", "ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT"]
except ImportError:
    __all__ = []