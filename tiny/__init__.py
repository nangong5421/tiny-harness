"""A tiny, pluggable agent harness."""

from .core import run
from .models import openai_compat
from .plugins import approve, clear_old, fit_context, limit_output
from .risk import danger, safe, warn

__all__ = ["approve", "clear_old", "danger", "fit_context", "limit_output", "openai_compat", "run", "safe", "warn"]
