import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Fusion.fusion import late_fusion


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run real RGB and thermal inference and print the late-fusion result."
    )
    parser.add_argument("--rgb", required=True, help="Path to the RGB leaf image.")
    parser.add_argument(
        "--thermal", required=True, help="Path to the corresponding thermal image."
    )
    args = parser.parse_args()

    result = late_fusion(args.rgb, args.thermal)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    rgb_ok = "error" not in result["rgb"]
    thermal_ok = "error" not in result["thermal"]
    if not rgb_ok or not thermal_ok:
        print(
            "\nFusion test did not complete both modalities. "
            "See the modality-specific error above.",
            file=sys.stderr,
        )
        return 1

    if not result["rgb"].get("disease") or not result["thermal"].get("severity"):
        print(
            "\nFusion test returned an incomplete modality result.",
            file=sys.stderr,
        )
        return 1

    print("\nBoth real model predictions are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
