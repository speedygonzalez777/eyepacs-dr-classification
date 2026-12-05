from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.train_convnext_tiny_5class import run_five_class
