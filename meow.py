import os

# Stage 1: Core Pipeline
from src.pipeline import main as stage1_main
# Stage 2: Feature Validation & Enhancement
from src.stage2_validation import main as stage2a_main
from src.stage2_core_icir import main as stage2_icir_main
from src.stage2b_feature_refinement import main as stage2b_main
from src.stage2c_lgbm_stability import main as stage2c_main
# Stage 3: Model Innovation
from src.stage3_mlp import main as stage3_mlp_main
from src.stage3_gated_mlp import main as stage3_gated_mlp_main
from src.stage3_dcn import main as stage3_dcn_main
from src.stage3_final_4model import main as stage3_final_4model_main
from src.stage3_train_all import main as stage3_train_all_main
from src.stage3_fusion_lite import main as stage3_fusion_lite_main


def main() -> None:
    stage = os.getenv("MEOW_STAGE", "stage1").strip().lower()

    # Stage 1
    if stage == "stage1":
        stage1_main()
        return

    # Stage 2: Feature Validation Pipeline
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

    # Stage 3: Model Innovation
    if stage == "stage3_mlp":
        stage3_mlp_main()
        return
    if stage == "stage3_gated_mlp":
        stage3_gated_mlp_main()
        return
    if stage == "stage3_dcn":
        stage3_dcn_main()
        return
    if stage == "stage3_final_4model":
        stage3_final_4model_main()
        return
    if stage == "stage3_train_all":
        stage3_train_all_main()
        return
    if stage == "stage3_fusion_lite":
        stage3_fusion_lite_main()
        return

    # Default: Stage 1
    stage1_main()


if __name__ == "__main__":
    main()
