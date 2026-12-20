FEATURE_COLUMNS = [
    "age",
    "gender",
    "total_bilirubin",
    "direct_bilirubin",
    "alkaline_phosphotase",
    "alamine_aminotransferase",
    "aspartate_aminotransferase",
    "total_proteins",
    "albumin",
    "albumin_globulin_ratio",
]
GENDER_COLUMN = "gender"
GENDER_INDEX = FEATURE_COLUMNS.index(GENDER_COLUMN)
NUMERIC_INDICES = [
    index for index, column in enumerate(FEATURE_COLUMNS) if column != GENDER_COLUMN
]
TARGET_NAME = "selector"
