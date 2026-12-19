"""
Streaming computer-use agent.

A continuous perceive -> decide -> act loop: the screen is watched at a fixed
frame rate with change detection, the instruction can arrive in pieces, and
actions run while perception keeps going. Every input action passes a safety
layer (human override, confirmation pauses, SecurityKernel).

Quick start (dry run, nothing touches your machine)::

    from src.agent.streaming import *
    loop = StreamingAgentLoop(SyntheticFrameSource([solid_thumb(0)]), my_policy)
    summary = asyncio.run(loop.run("open the browser"))
"""
from .events import (Action, ActionKind, ActionResult, Frame, InstructionChunk,
                     LoopEvent, LoopEventType, ResultStatus)
from .executor import ActionExecutor, DesktopExecutor, DryRunExecutor, GuideExecutor
from .frames import FrameDiffer, FrameSource, ScreenFrameSource, SyntheticFrameSource, solid_thumb
from .loop import StreamingAgentLoop
from .policy import (ModelStreamingPolicy, PolicyContext, Rule, ScriptedPolicy,
                     StreamingPolicy, anthropic_vision_complete, parse_actions,
                     router_complete)
from .assistant import Assistant
from .instant import InstantCommands, InstantPolicy
from .knowledge import Knowledge
from .learning import Experience, SkillMemory, TierNet
from .gestures import Calibrator, GestureController, PointerMapper
from .router import TieredPolicy
from .models import (ClaudeCodeSession, ModelHandle, anthropic_complete, anthropic_stream,
                     command_complete, image_mime, is_vision, make_complete, make_model,
                     openai_compatible_complete, openai_compatible_stream)
from .policy import SYSTEM_PROMPT, IncrementalActionParser
from .voice import FasterWhisperTranscriber, Transcriber, VoiceListener
from .safety import find_secret
from .safety import GateDecision, HumanOverrideMonitor, SafetyGate, deny_all

__all__ = [
    "Action", "ActionKind", "ActionResult", "Frame", "InstructionChunk", "LoopEvent",
    "LoopEventType", "ResultStatus", "ActionExecutor", "DesktopExecutor", "DryRunExecutor",
    "FrameDiffer", "FrameSource", "ScreenFrameSource", "SyntheticFrameSource", "solid_thumb",
    "StreamingAgentLoop", "ModelStreamingPolicy", "PolicyContext", "Rule", "ScriptedPolicy",
    "StreamingPolicy", "anthropic_vision_complete", "parse_actions", "router_complete",
    "GateDecision", "HumanOverrideMonitor", "SafetyGate", "deny_all",
    "anthropic_complete", "command_complete", "is_vision", "make_complete",
    "openai_compatible_complete", "InstantCommands", "InstantPolicy", "Assistant", "Knowledge", "ClaudeCodeSession",
    "ModelHandle", "anthropic_stream", "image_mime", "make_model", "openai_compatible_stream",
    "IncrementalActionParser", "SYSTEM_PROMPT", "Experience", "SkillMemory", "TierNet",
    "TieredPolicy", "find_secret", "Calibrator", "GestureController", "PointerMapper", "FasterWhisperTranscriber", "Transcriber", "VoiceListener",
]
