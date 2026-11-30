"""SoMem: Self-Organized Memory for LLM agents."""
from .config import Config, load_config
from .workspace import Workspace

__all__ = ["Config", "load_config", "Workspace"]
__version__ = "0.1.0"
