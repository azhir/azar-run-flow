"""Optional autonomous research layer on top of AzarRunFlow.

Independent of any research repository: it drives a repo only through its
command line (Hydra overrides) and reads results back from MLflow.
Prefect (``flows``) and Claude Code (``agents.ClaudeCodeAgent``) are optional.
"""

from .agents import AgentDecision, ClaudeCodeAgent, HeuristicAgent
from .loop import ResearchLoop
from .protocol import ProtocolError, ResearchProtocol, load_protocol
from .proposal import validate_proposal
from .study import Study

__all__ = [
    "AgentDecision",
    "ClaudeCodeAgent",
    "HeuristicAgent",
    "ProtocolError",
    "ResearchLoop",
    "ResearchProtocol",
    "Study",
    "load_protocol",
    "validate_proposal",
]
