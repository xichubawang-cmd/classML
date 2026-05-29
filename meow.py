import os

from src.pipeline import main as stage1_main
from src.stage2_validation import main as stage2a_main
from src.stage2_core_icir import main as stage2_icir_main
from src.stage2b_feature_refinement import main as stage2b_main
from src.stage2c_lgbm_stability import main as stage2c_main
from src.stage3_mlp import main as stage3_mlp_main


def main() -> None:
    stage = os.getenv("MEOW_STAGE", "stage1").strip().lower()
    if stage == "stage2a":
        stage2a_main()
        return
    if stage == "stage2_icir":
        stage2_icir_main()
        return
    if stage == "stage2b":
        stage2b_main()
        return
    if stage == "stage2c":
        stage2c_main()
        return
    if stage == "stage3_mlp":
        stage3_mlp_main()
        return
    stage1_main()


if __name__ == "__main__":
    main()
