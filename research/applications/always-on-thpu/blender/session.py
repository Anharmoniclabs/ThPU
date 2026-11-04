"""Pass this script to Blender with --python to opt this process into ThPU routing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thpu_session

thpu_session.start()
