import os

from src.pipeline import main as stage1_main
from src.stage2_validation import main as stage2a_main
from src.stage2_core_icir import main as stage2_icir_main


def main() -> None:
    stage = os.getenv("MEOW_STAGE", "stage1").strip().lower()
    if stage == "stage2a":
        stage2a_main()
        return
    if stage == "stage2_icir":
        stage2_icir_main()
        return
    stage1_main()


if __name__ == "__main__":
    main()
