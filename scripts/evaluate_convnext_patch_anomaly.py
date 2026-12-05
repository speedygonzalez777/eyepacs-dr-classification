from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anomaly.patch.evaluate_convnext_patch_anomaly import main


if __name__ == "__main__":
    main()
