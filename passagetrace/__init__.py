"""PassageTrace: an agent that hunts, live, for the sources of a manuscript's passages."""
from .agent import Config, Result, check, run
from .api import Report, check_manuscript
from .judge import load_judge

__version__ = "1.0.0"
__all__ = ["check_manuscript", "Report", "load_judge", "Config", "Result", "check", "run", "__version__"]
