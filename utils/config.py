"""Data and training settings for the submitted eight-epoch soft-tree model."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "train": "train_202608_0920.csv",
    "test": "test_202609.csv",
}
ROW_COUNTS = {"train": 5_267_074, "test": 911_415}
WINDOWS = {
    "early": ("2026-09-03", "2026-09-12"),
    "late": ("2026-09-12", "2026-09-21"),
    "aug": ("2026-08-25", "2026-09-03"),
    "official": ("2026-09-21", "2026-09-30"),
}
CATEGORIES = (
    "lgs_company_nm", "shpp_chnl", "shpp_prvn_nm", "shpp_city_nm",
    "stk_cate_tp_nm", "combine_flag", "combine_type", "start_airport_cd",
    "end_airport_cd", "mode_category", "business_tp", "operation_type",
    "route_cat", "sale_area", "send_country_nm",
)
DAY = 86_400
SEED = 371
EPOCHS = 8
BATCH_SIZE = 8192
MIN_CHANNEL_SUPPORT = 80
