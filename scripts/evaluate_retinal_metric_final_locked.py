from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.retinal_metric.evaluate_retinal_metric_final_locked import main


if __name__ == "__main__":
    main()
