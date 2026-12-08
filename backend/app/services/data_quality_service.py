def calculate_data_quality(profile: dict):

    total_rows = profile["total_rows"]

    total_columns = profile["total_columns"]

    missing_values = profile["total_missing_values"]

    duplicate_rows = profile["duplicate_rows"]

    total_cells = total_rows * total_columns

    if total_cells == 0:
        completeness_score = 0.0
    else:
        completeness_score = (
            (total_cells - missing_values)
            / total_cells
        ) * 100

    if total_rows == 0:
        uniqueness_score = 0.0
    else:
        uniqueness_score = (
            (total_rows - duplicate_rows)
            / total_rows
        ) * 100

    quality_score = (
        completeness_score + uniqueness_score
    ) / 2

    return {
        "completeness_score": round(
            completeness_score, 2
        ),
        "uniqueness_score": round(
            uniqueness_score, 2
        ),
        "overall_quality_score": round(
            quality_score, 2
        )
    }