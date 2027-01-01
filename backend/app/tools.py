
import pandas as pd


# --------------------------------------------------
# TOOL 1: Get information about every column
# --------------------------------------------------

def get_column_info(df):
    """
    Get information about every column in the dataset.
    """

    column_info = {}

    for column in df.columns:
        column_info[column] = {
            "data_type": str(df[column].dtype),
            "missing_values": int(df[column].isnull().sum()),
            "unique_values": int(df[column].nunique()),
            "is_numeric": bool(
                pd.api.types.is_numeric_dtype(df[column])
            )
        }

    return column_info


# --------------------------------------------------
# TOOL 2: Get an overall dataset summary
# --------------------------------------------------

def get_dataset_summary(df):
    """
    Generate an overall summary of the dataset.
    """

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    summary = {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "numerical_columns_count": len(numerical_columns),
        "categorical_columns_count": len(categorical_columns),
        "total_missing_values": int(df.isnull().sum().sum()),
        "total_duplicate_rows": int(df.duplicated().sum()),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "memory_usage_kb": round(
            float(df.memory_usage(deep=True).sum() / 1024), 2
        )
    }

    return summary


# --------------------------------------------------
# TOOL 3: Filter dataset rows dynamically
# --------------------------------------------------

def filter_data(df, column, operator, value=None):
    """
    Filter rows using a column, operator and value.

    Supported operators:
        eq, ne, gt, gte, lt, lte,
        contains, in, not_in, is_null, not_null
    """

    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")

    allowed_operators = [
        "eq", "ne", "gt", "gte", "lt", "lte",
        "contains", "in", "not_in",
        "is_null", "not_null"
    ]

    if operator not in allowed_operators:
        raise ValueError(f"Unsupported operator: {operator}")

    series = df[column]

    if operator == "eq":
        mask = series == value

    elif operator == "ne":
        mask = series != value

    elif operator == "gt":
        mask = series > value

    elif operator == "gte":
        mask = series >= value

    elif operator == "lt":
        mask = series < value

    elif operator == "lte":
        mask = series <= value

    elif operator == "contains":
        mask = (
            series.astype("string")
            .str.contains(str(value), case=False, na=False, regex=False)
        )

    elif operator == "in":
        if not isinstance(value, (list, tuple, set)):
            raise ValueError("'in' operator requires a list of values")

        mask = series.isin(value)

    elif operator == "not_in":
        if not isinstance(value, (list, tuple, set)):
            raise ValueError("'not_in' operator requires a list of values")

        mask = ~series.isin(value)

    elif operator == "is_null":
        mask = series.isnull()

    else:  # not_null
        mask = series.notnull()

    return df.loc[mask].copy()


# --------------------------------------------------
# TOOL 4: Perform dynamic group-by aggregation
# --------------------------------------------------

def aggregate_data(df, group_column=None, target_column=None, operation="mean"):
    """
    Perform aggregation on a dataset.
    Supports grouped aggregation (when group_column is provided)
    and overall dataset aggregation (when group_column is None).

    Supported operations:
        mean, sum, min, max, count
    """

    if target_column is None and group_column is not None:
        target_column = group_column
        group_column = None
    elif group_column == target_column:
        group_column = None

    if target_column is None:
        raise ValueError("Target column is required for aggregation.")

    if isinstance(target_column, list):
        if not target_column:
            raise ValueError("Target column list cannot be empty.")
        for col in target_column:
            if col not in df.columns:
                raise ValueError(f"Column not found: {col}")
            if operation in ["mean", "sum", "min", "max"]:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    raise ValueError(
                        f"Target column must be numerical for {operation}"
                    )
    else:
        if target_column not in df.columns:
            raise ValueError(f"Column not found: {target_column}")

        if operation in ["mean", "sum", "min", "max"]:
            if not pd.api.types.is_numeric_dtype(df[target_column]):
                raise ValueError(
                    f"Target column must be numerical for {operation}"
                )

    if group_column is not None and group_column not in df.columns:
        raise ValueError(f"Column not found: {group_column}")

    allowed_operations = ["mean", "sum", "min", "max", "count"]

    if operation not in allowed_operations:
        raise ValueError(f"Unsupported operation: {operation}")

    if group_column is not None:
        result = (
            df.groupby(group_column, dropna=False)[target_column]
            .agg(operation)
            .reset_index(name="result")
        )
    else:
        if isinstance(target_column, list):
            result = pd.DataFrame([
                {"target_column": col, "result": df[col].agg(operation)}
                for col in target_column
            ])
        else:
            val = df[target_column].agg(operation)
            result = pd.DataFrame([{"result": val}])

    return result


# --------------------------------------------------
# TOOL 5: Calculate group share / percentage of total
# --------------------------------------------------

def calculate_percentage(
    df,
    group_column,
    target_column,
    operation="sum",
    group_value=None
):
    """
    Calculate each group's (or a specific group's) percentage share of the
    overall dataset total using exact Python arithmetic:
        (group_value_total / overall_total) * 100

    Supported additive operations:
        sum, count
    """
    if group_column not in df.columns:
        raise ValueError(f"Column not found: {group_column}")

    if target_column not in df.columns:
        raise ValueError(f"Column not found: {target_column}")

    if operation not in ["sum", "count"]:
        raise ValueError(
            f"Unsupported percentage operation: {operation}. Use 'sum' or 'count'."
        )

    if operation == "sum" and not pd.api.types.is_numeric_dtype(df[target_column]):
        raise ValueError(
            f"Target column must be numerical for {operation}"
        )

    grouped = (
        df.groupby(group_column, dropna=False)[target_column]
        .agg(operation)
        .reset_index(name="value")
    )

    overall_total = float(grouped["value"].sum())
    if overall_total == 0:
        raise ValueError(
            "Cannot calculate percentage because the overall total is zero."
        )

    grouped["value"] = grouped["value"].astype(float)
    grouped["overall_total"] = overall_total
    grouped["percentage"] = ((grouped["value"] / overall_total) * 100.0).round(2)
    grouped = grouped.sort_values(by="value", ascending=False).reset_index(drop=True)

    if group_value is not None:
        target_str = str(group_value).strip()
        exact_mask = grouped[group_column].astype(str).str.strip() == target_str
        if exact_mask.any():
            return grouped.loc[exact_mask].reset_index(drop=True)

        ci_mask = grouped[group_column].astype(str).str.strip().str.lower() == target_str.lower()
        if ci_mask.any():
            return grouped.loc[ci_mask].reset_index(drop=True)

        raise ValueError(
            f"Group value '{group_value}' not found in column '{group_column}'."
        )

    return grouped
