#!/usr/bin/env python3
"""Streamlit demo for federated learning with privacy."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.viz.streamlit_app import create_streamlit_app

if __name__ == "__main__":
    create_streamlit_app()
