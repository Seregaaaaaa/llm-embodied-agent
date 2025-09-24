"""
Few-Shot Prompting approach for Action Sequencing.

This module implements the Few-Shot method for generating action sequences
by providing examples and logical rules to the LLM.
"""

from .action_sequencer_fs import ActionSequencerFewShot
from .prompts import ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT

__all__ = ["ActionSequencerFewShot", "ACTION_SEQUENCING_FEW_SHOT_SYSTEM_PROMPT"]