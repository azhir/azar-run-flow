"""Optional autonomous research layer on top of AzarRunFlow.

Independent of any research repository: it drives a repo only through its
command line (Hydra overrides) and reads results back from MLflow.
"""

from .protocol import ProtocolError, ResearchProtocol, load_protocol
from .proposal import validate_proposal

__all__ = ["ProtocolError", "ResearchProtocol", "load_protocol", "validate_proposal"]
