"""opensomem: an independent, open implementation of SoMem (self-organized memory for LLM agents).

SoMem is the method of Fu, Qi et al., "Can LLM Agents Organize Their Own Memory?" (arXiv 2611.11929).
This package is not affiliated with the paper's authors; their official code is github.com/Qi202/SoMem.
"""
from .config import Config, load_config
from .workspace import Workspace

__all__ = ["Config", "load_config", "Workspace"]
__version__ = "0.1.1"
