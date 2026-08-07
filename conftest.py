"""
conftest.py
===========
Shared pytest fixtures and configuration.
Adds project root to sys.path so imports work without installation.
"""
import sys
from pathlib import Path

# Ensure the project root is importable in all test modules
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
