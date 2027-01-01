
import pandas as pd
import pytest

from app.tools import (
    get_column_info,
    get_dataset_summary,
    filter_data,
    aggregate_data,
    calculate_percentage
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Name": ["Rahul", "Priya", "Amit", "Sneha", None],
        "Age": [21, 22, 21, 24, 23],
        "Salary": [30000, 40000, 35000, 50000, 45000],
        "City": ["Delhi", "Mumbai", "Delhi", "Chennai", "Mumbai"]
    })


# --------------------------------------------------
# Tests for get_column_info()
# --------------------------------------------------

def test_get_column_info(sample_df):
    result = get_column_info(sample_df)

    assert "Age" in result
    assert result["Age"]["is_numeric"] is True
    assert result["Name"]["is_numeric"] is False
    assert result["Name"]["missing_values"] == 1
    assert result["Age"]["unique_values"] == 4


# --------------------------------------------------
# Tests for get_dataset_summary()
# --------------------------------------------------

def test_get_dataset_summary(sample_df):
    result = get_dataset_summary(sample_df)

    assert result["total_rows"] == 5
    assert result["total_columns"] == 4
    assert result["numerical_columns_count"] == 2
    assert result["categorical_columns_count"] == 2
    assert result["total_missing_values"] == 1
    assert result["total_duplicate_rows"] == 0
    assert "Age" in result["numerical_columns"]


# --------------------------------------------------
# Tests for filter_data()
# --------------------------------------------------

def test_filter_data_greater_than(sample_df):
    result = filter_data(
        sample_df, "Salary", "gt", 35000
    )

    assert len(result) == 3
    assert (result["Salary"] > 35000).all()


def test_filter_data_equal(sample_df):
    result = filter_data(
        sample_df, "City", "eq", "Delhi"
    )

    assert len(result) == 2
    assert (result["City"] == "Delhi").all()


def test_filter_data_contains(sample_df):
    result = filter_data(
        sample_df, "Name", "contains", "a"
    )

    assert len(result) == 4


def test_filter_data_in(sample_df):
    result = filter_data(
        sample_df, "City", "in", ["Delhi", "Chennai"]
    )

    assert len(result) == 3


def test_filter_data_is_null(sample_df):
    result = filter_data(
        sample_df, "Name", "is_null"
    )

    assert len(result) == 1


def test_filter_data_not_null(sample_df):
    result = filter_data(
        sample_df, "Name", "not_null"
    )

    assert len(result) == 4


def test_filter_data_invalid_column(sample_df):
    with pytest.raises(ValueError):
        filter_data(sample_df, "Invalid", "eq", 10)


def test_filter_data_invalid_operator(sample_df):
    with pytest.raises(ValueError):
        filter_data(sample_df, "Age", "invalid", 10)


# --------------------------------------------------
# Tests for aggregate_data()
# --------------------------------------------------

def test_aggregate_data_mean(sample_df):
    result = aggregate_data(
        sample_df, "City", "Salary", "mean"
    )

    assert len(result) == 3

    delhi_mean = result.loc[
        result["City"] == "Delhi", "result"
    ].iloc[0]

    assert delhi_mean == 32500


def test_aggregate_data_sum(sample_df):
    result = aggregate_data(
        sample_df, "City", "Salary", "sum"
    )

    delhi_sum = result.loc[
        result["City"] == "Delhi", "result"
    ].iloc[0]

    assert delhi_sum == 65000


def test_aggregate_data_invalid_column(sample_df):
    with pytest.raises(ValueError):
        aggregate_data(
            sample_df, "Invalid", "Salary", "mean"
        )


def test_aggregate_data_invalid_operation(sample_df):
    with pytest.raises(ValueError):
        aggregate_data(
            sample_df, "City", "Salary", "median"
        )


def test_aggregate_data_non_numeric_mean(sample_df):
    with pytest.raises(ValueError):
        aggregate_data(
            sample_df, "City", "Name", "mean"
        )


def test_aggregate_data_overall_sum(sample_df):
    result = aggregate_data(sample_df, target_column="Salary", operation="sum")
    assert len(result) == 1
    assert result["result"].iloc[0] == 200000


def test_aggregate_data_overall_mean(sample_df):
    result = aggregate_data(sample_df, target_column="Salary", operation="mean")
    assert len(result) == 1
    assert result["result"].iloc[0] == 40000.0


def test_aggregate_data_multi_column(sample_df):
    result = aggregate_data(
        sample_df,
        target_column=["Salary", "Age"],
        operation="sum"
    )
    assert len(result) == 2
    salary_res = result.loc[result["target_column"] == "Salary", "result"].iloc[0]
    age_res = result.loc[result["target_column"] == "Age", "result"].iloc[0]
    assert salary_res == 200000
    assert age_res == 111


def test_aggregate_data_same_group_and_target_fallback(sample_df):
    result = aggregate_data(
        sample_df,
        group_column="Salary",
        target_column="Salary",
        operation="sum"
    )
    assert len(result) == 1
    assert result["result"].iloc[0] == 200000


def test_aggregate_data_missing_target_column(sample_df):
    with pytest.raises(ValueError):
        aggregate_data(sample_df, group_column="City", target_column=None)


def test_aggregate_data_invalid_target_column(sample_df):
    with pytest.raises(ValueError):
        aggregate_data(sample_df, target_column="NonExistent")


# --------------------------------------------------
# Tests for calculate_percentage()
# --------------------------------------------------

def test_calculate_percentage_specific_group_sum(sample_df):
    result = calculate_percentage(
        sample_df,
        group_column="City",
        target_column="Salary",
        operation="sum",
        group_value="Mumbai"
    )
    assert len(result) == 1
    assert result.iloc[0]["City"] == "Mumbai"
    assert result.iloc[0]["value"] == pytest.approx(85000.0)
    assert result.iloc[0]["overall_total"] == pytest.approx(200000.0)
    assert result.iloc[0]["percentage"] == pytest.approx(42.5)


def test_calculate_percentage_all_groups_sum_and_count(sample_df):
    sum_res = calculate_percentage(
        sample_df,
        group_column="City",
        target_column="Salary",
        operation="sum"
    )
    assert len(sum_res) == 3
    assert sum_res["percentage"].sum() == pytest.approx(100.0)
    # Sorted descending by value
    assert sum_res.iloc[0]["City"] == "Mumbai"

    count_res = calculate_percentage(
        sample_df,
        group_column="City",
        target_column="City",
        operation="count",
        group_value="delhi"  # case-insensitive match
    )
    assert len(count_res) == 1
    assert count_res.iloc[0]["City"] == "Delhi"
    assert count_res.iloc[0]["percentage"] == pytest.approx(40.0)


def test_calculate_percentage_validation_errors(sample_df):
    with pytest.raises(ValueError, match="Column not found"):
        calculate_percentage(sample_df, "Missing", "Salary", "sum")

    with pytest.raises(ValueError, match="Unsupported percentage operation"):
        calculate_percentage(sample_df, "City", "Salary", "mean")

    with pytest.raises(ValueError, match="Target column must be numerical"):
        calculate_percentage(sample_df, "City", "Name", "sum")

    with pytest.raises(ValueError, match="not found in column"):
        calculate_percentage(sample_df, "City", "Salary", "sum", group_value="Kolkata")

    zero_df = pd.DataFrame({"City": ["A", "B"], "Amount": [0, 0]})
    with pytest.raises(ValueError, match="overall total is zero"):
        calculate_percentage(zero_df, "City", "Amount", "sum")
