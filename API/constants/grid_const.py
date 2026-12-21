# US bounding box for cull
US_BOUNDING_BOX = {
    "top": 49.3457868,  # north lat
    "left": -124.7844079,  # west long
    "right": -66.9513812,  # east long
    "bottom": 24.7433195,  # south lat
}
# Grid boundary constants for model index checks. Indices are 0-based: the
# largest valid index is the grid size minus one.
# HRRR is 1799 x 1059. The stores are padded to 1800 x 1060 for chunking, so
# index 1799 / 1059 is an all-NaN padding cell, not data.
HRRR_X_MIN = 0
HRRR_Y_MIN = 0
HRRR_X_MAX = 1798
HRRR_Y_MAX = 1058

NBM_X_MIN = 1
NBM_Y_MIN = 1
NBM_X_MAX = 2344
NBM_Y_MAX = 1596

RTMA_RU_X_MIN = 1
RTMA_RU_Y_MIN = 1
RTMA_RU_X_MAX = 2344
RTMA_RU_Y_MAX = 1596
RTMA_RU_CENTRAL_LONG = 265.0
RTMA_RU_CENTRAL_LAT = 25.0
RTMA_RU_PARALLEL = 25.0
RTMA_RU_AXIS = 6371200
RTMA_RU_MIN_X = -3271152.8
RTMA_RU_MIN_Y = -263793.46
RTMA_RU_DELTA = 2539.703000
