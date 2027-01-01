
import json
import pandas as pd
import pytest

from app.agent import create_tools, execute_tool, analyze_dataset


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "City": [
            "Delhi",
            "Mumbai",
            "Chennai",
            "Delhi",
            "Mumbai"
        ],
        "Sales": [500, 800, 400, 700, 900],
        "Profit": [100, 200, 80, 150, 250]
    })


def make_tool_call(name, arguments):
    return {
        "function": {
            "name": name,
            "arguments": arguments
        }
    }


# DAY 9 TESTS


def test_create_tools(sample_df):
    tools = create_tools(sample_df)

    tool_names = [
        tool["function"]["name"]
        for tool in tools
    ]

    assert len(tool_names) == 7

    assert "get_dataset_summary" in tool_names
    assert "get_column_info" in tool_names
    assert "filter_data" in tool_names
    assert "aggregate_data" in tool_names
    assert "calculate_percentage" in tool_names
    assert "correlation_analysis" in tool_names
    assert "visualize_data" in tool_names


def test_dataset_summary_tool(sample_df):
    call = make_tool_call(
        "get_dataset_summary",
        {}
    )

    result = execute_tool(sample_df, call)

    assert result["total_rows"] == 5
    assert result["total_columns"] == 3
    assert result["total_missing_values"] == 0


def test_column_info_tool(sample_df):
    call = make_tool_call(
        "get_column_info",
        {}
    )

    result = execute_tool(sample_df, call)

    assert "City" in result
    assert "Sales" in result
    assert result["Sales"]["is_numeric"] is True


def test_filter_tool(sample_df):
    call = make_tool_call(
        "filter_data",
        {
            "column": "Sales",
            "operator": "gt",
            "value": 600
        }
    )

    result = execute_tool(sample_df, call)

    assert len(result) == 3

    assert all(
        row["Sales"] > 600
        for row in result
    )


def test_aggregate_tool(sample_df):
    call = make_tool_call(
        "aggregate_data",
        {
            "group_column": "City",
            "target_column": "Sales",
            "operation": "mean"
        }
    )

    result = execute_tool(sample_df, call)

    assert len(result) == 3

    city_results = {
        row["City"]: row["result"]
        for row in result
    }

    assert city_results["Delhi"] == 600
    assert city_results["Mumbai"] == 850
    assert city_results["Chennai"] == 400


def test_correlation_tool(sample_df):
    call = make_tool_call(
        "correlation_analysis",
        {
            "columns": ["Sales", "Profit"],
            "method": "pearson"
        }
    )

    result = execute_tool(sample_df, call)

    assert "Sales" in result
    assert "Profit" in result["Sales"]

    assert result["Sales"]["Sales"] == pytest.approx(1.0)


def test_invalid_tool(sample_df):
    call = make_tool_call(
        "unknown_tool",
        {}
    )

    with pytest.raises(ValueError):
        execute_tool(sample_df, call)


def test_invalid_filter_column(sample_df):
    call = make_tool_call(
        "filter_data",
        {
            "column": "Unknown",
            "operator": "gt",
            "value": 100
        }
    )

    with pytest.raises(ValueError):
        execute_tool(sample_df, call)


def test_invalid_aggregation_column(sample_df):
    call = make_tool_call(
        "aggregate_data",
        {
            "group_column": "City",
            "target_column": "Unknown",
            "operation": "mean"
        }
    )

    with pytest.raises(ValueError):
        execute_tool(sample_df, call)


def test_invalid_correlation_column(sample_df):
    call = make_tool_call(
        "correlation_analysis",
        {
            "columns": ["Sales", "Unknown"],
            "method": "pearson"
        }
    )

    with pytest.raises(ValueError):
        execute_tool(sample_df, call)


# DAY 10 VISUALIZATION TESTS


def test_bar_visualization(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "bar",
            "x_column": "City",
            "y_column": "Sales",
            "title": "Sales by City"
        }
    )

    result = execute_tool(sample_df, call)

    assert result["chart_type"] == "bar"
    assert result["x_column"] == "City"
    assert result["y_column"] == "Sales"
    assert result["title"] == "Sales by City"

    assert "figure" in result
    assert result["figure"]["data"][0]["type"] == "bar"


def test_line_visualization(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "line",
            "x_column": "City",
            "y_column": "Sales"
        }
    )

    result = execute_tool(sample_df, call)

    assert result["chart_type"] == "line"
    assert result["figure"]["data"][0]["type"] == "scatter"


def test_histogram_visualization(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "histogram",
            "x_column": "Sales"
        }
    )

    result = execute_tool(sample_df, call)

    assert result["chart_type"] == "histogram"
    assert result["x_column"] == "Sales"
    assert result["figure"]["data"][0]["type"] == "histogram"


def test_scatter_visualization(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "scatter",
            "x_column": "Sales",
            "y_column": "Profit"
        }
    )

    result = execute_tool(sample_df, call)

    assert result["chart_type"] == "scatter"
    assert result["x_column"] == "Sales"
    assert result["y_column"] == "Profit"
    assert result["figure"]["data"][0]["type"] == "scatter"


def test_invalid_visualization_column(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "bar",
            "x_column": "Unknown",
            "y_column": "Sales"
        }
    )

    with pytest.raises(ValueError):
        execute_tool(sample_df, call)


def get_trace_y(trace):
    y = trace["y"]
    if isinstance(y, dict) and "bdata" in y:
        import base64
        import numpy as np
        return list(np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"]))
    return list(y)


def test_bar_visualization_aggregates_sums_by_category(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "bar",
            "x_column": "City",
            "y_column": "Sales"
        }
    )

    result = execute_tool(sample_df, call)
    trace = result["figure"]["data"][0]

    # Exactly one bar per unique category (no horizontal stripes/stacked rows)
    assert len(trace["x"]) == 3
    y_values = get_trace_y(trace)
    assert len(y_values) == 3

    city_totals = dict(zip(trace["x"], y_values))
    assert city_totals["Delhi"] == 1200  # 500 + 700
    assert city_totals["Mumbai"] == 1700  # 800 + 900
    assert city_totals["Chennai"] == 400


def test_bar_visualization_supports_mean_aggregation(sample_df):
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "bar",
            "x_column": "City",
            "y_column": "Sales",
            "aggregation": "mean"
        }
    )

    result = execute_tool(sample_df, call)
    trace = result["figure"]["data"][0]

    assert len(trace["x"]) == 3
    y_values = get_trace_y(trace)
    city_means = dict(zip(trace["x"], y_values))
    assert city_means["Delhi"] == 600.0  # (500 + 700) / 2
    assert city_means["Mumbai"] == 850.0  # (800 + 900) / 2
    assert city_means["Chennai"] == 400.0


def test_bar_visualization_without_duplicate_categories():
    df = pd.DataFrame({
        "Country": ["USA", "Canada", "Mexico"],
        "Revenue": [1000, 500, 300]
    })
    call = make_tool_call(
        "visualize_data",
        {
            "chart_type": "bar",
            "x_column": "Country",
            "y_column": "Revenue"
        }
    )

    result = execute_tool(df, call)
    trace = result["figure"]["data"][0]

    assert len(trace["x"]) == 3
    y_values = get_trace_y(trace)
    country_revenue = dict(zip(trace["x"], y_values))
    assert country_revenue["USA"] == 1000
    assert country_revenue["Canada"] == 500
    assert country_revenue["Mexico"] == 300


def test_analyze_dataset_fails_gracefully_when_visualization_fails(
    monkeypatch,
    sample_df
):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [],
            "tool_calls_count": 1,
            "final_message": "The requested visualization could not be generated.",
            "stop_reason": "visualization_failed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    with pytest.raises(ValueError) as excinfo:
        analyze_dataset(
            sample_df,
            "Create a bar chart of Sales by NonExistentColumn."
        )

    assert "could not be generated" in str(excinfo.value)
    assert "successfully" not in str(excinfo.value)


def test_analyze_dataset_valid_figure(monkeypatch, sample_df):
    figure_data = {"data": [{"x": ["Delhi", "Mumbai"], "y": [500, 800]}], "layout": {}}
    captured_calls = []

    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [{
                "tool": "visualize_data",
                "arguments": {"chart_type": "bar", "x_column": "City", "y_column": "Sales"},
                "results": {
                    "chart_type": "bar",
                    "x_column": "City",
                    "y_column": "Sales",
                    "figure": figure_data
                }
            }],
            "tool_calls_count": 1,
            "final_message": "Visualization generated.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    class MockOllamaResponse:
        status_code = 200
        is_redirect = False

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "summary": "Generated a bar chart of Sales by City.",
                        "key_findings": ["The bar chart compares Sales across Delhi and Mumbai."]
                    })
                }
            }

    def fake_post(self, method, url, json=None, **kwargs):
        captured_calls.append({"url": url, "json": json, **kwargs})
        return MockOllamaResponse()

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)
    monkeypatch.setattr("requests.Session.request", fake_post)

    response = analyze_dataset(
        sample_df,
        "Create a bar chart showing Sales by City."
    )

    assert len(captured_calls) == 1
    assert captured_calls[0]["url"].endswith("/api/chat")
    assert captured_calls[0]["allow_redirects"] is False
    assert captured_calls[0]["json"]["format"] == "json"

    assert response["selected_tool"] == "visualize_data"
    # Preserves valid figures in tool_results / results for the frontend
    assert response["results"]["figure"] == figure_data
    assert response["tool_results"][0]["results"]["figure"] == figure_data
    assert response["summary"] == "Generated a bar chart of Sales by City."
    assert response["key_findings"] == ["The bar chart compares Sales across Delhi and Mumbai."]
    assert response["stop_reason"] == "completed"


def test_analyze_dataset_missing_figure_raises(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [{
                "tool": "visualize_data",
                "arguments": {"chart_type": "bar", "x_column": "City", "y_column": "Sales"},
                "results": {
                    "chart_type": "bar",
                    "x_column": "City",
                    "y_column": "Sales"
                    # missing 'figure'
                }
            }],
            "tool_calls_count": 1,
            "final_message": "The requested visualization could not be generated.",
            "stop_reason": "visualization_failed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    with pytest.raises(ValueError) as excinfo:
        analyze_dataset(
            sample_df,
            "Create a bar chart showing Sales by City."
        )

    assert "could not be generated" in str(excinfo.value)
    assert "successfully" not in str(excinfo.value)


def test_analyze_dataset_empty_figure_raises(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [{
                "tool": "visualize_data",
                "arguments": {"chart_type": "bar", "x_column": "City", "y_column": "Sales"},
                "results": {
                    "chart_type": "bar",
                    "x_column": "City",
                    "y_column": "Sales",
                    "figure": {}  # empty dict figure
                }
            }],
            "tool_calls_count": 1,
            "final_message": "The requested visualization could not be generated.",
            "stop_reason": "visualization_failed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    with pytest.raises(ValueError) as excinfo:
        analyze_dataset(
            sample_df,
            "Create a bar chart showing Sales by City."
        )

    assert "could not be generated" in str(excinfo.value)
    assert "successfully" not in str(excinfo.value)


def test_analyze_dataset_executor_exception_raises(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [],
            "tool_calls_count": 1,
            "final_message": "The requested visualization could not be generated.",
            "stop_reason": "visualization_failed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    with pytest.raises(ValueError) as excinfo:
        analyze_dataset(
            sample_df,
            "Plot Sales vs City."
        )

    assert "could not be generated" in str(excinfo.value)


def test_analyze_dataset_ordinary_aggregation_unaffected(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [{
                "tool": "aggregate_data",
                "arguments": {"group_column": "City", "target_column": "Sales", "operation": "mean"},
                "results": [{"City": "Delhi", "result": 600}]
            }],
            "tool_calls_count": 1,
            "final_message": "Mean sales calculated.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    response = analyze_dataset(
        sample_df,
        "What is the average sales for each city?"
    )

    assert response["selected_tool"] == "aggregate_data"
    assert "Delhi" in response["summary"]
    assert response["stop_reason"] == "completed"


def test_analyze_dataset_compound_request(monkeypatch, sample_df):
    figure_data = {"data": [{"x": ["Delhi", "Mumbai"], "y": [600, 800]}], "layout": {}}
    captured_calls = []

    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [
                {
                    "tool": "aggregate_data",
                    "arguments": {"group_column": "City", "target_column": "Sales", "operation": "mean"},
                    "results": [{"City": "Delhi", "result": 600}, {"City": "Mumbai", "result": 800}]
                },
                {
                    "tool": "visualize_data",
                    "arguments": {"chart_type": "bar", "x_column": "City", "y_column": "Sales", "aggregation": "mean"},
                    "results": {
                        "chart_type": "bar",
                        "x_column": "City",
                        "y_column": "Sales",
                        "aggregation": "mean",
                        "figure": figure_data
                    }
                }
            ],
            "tool_calls_count": 2,
            "final_message": "Calculated the average sales and created the bar chart.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    class MockOllamaResponse:
        status_code = 200
        is_redirect = False

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "summary": "Calculated average Sales by City and generated a bar chart.",
                        "key_findings": ["A bar chart of average Sales by City was generated."]
                    })
                }
            }

    def fake_post(self, method, url, json=None, **kwargs):
        captured_calls.append({"url": url, "json": json, **kwargs})
        return MockOllamaResponse()

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)
    monkeypatch.setattr("requests.Session.request", fake_post)

    response = analyze_dataset(
        sample_df,
        "Calculate average Profit by Category and create a bar chart."
    )

    assert len(captured_calls) == 1
    assert captured_calls[0]["url"].endswith("/api/chat")
    assert captured_calls[0]["allow_redirects"] is False
    assert captured_calls[0]["json"]["format"] == "json"

    assert len(response["tool_results"]) == 2
    assert response["tool_results"][0]["tool"] == "aggregate_data"
    assert response["tool_results"][1]["tool"] == "visualize_data"
    assert response["tool_results"][1]["results"]["figure"] == figure_data
    assert response["summary"] == "Calculated average Sales by City and generated a bar chart."
    # Preserves both the LLM explanation and deterministic aggregation findings
    assert any("bar chart" in finding.lower() for finding in response["key_findings"])
    assert any("Mumbai" in finding for finding in response["key_findings"])
    assert response["stop_reason"] == "completed"


def test_execute_tool_aggregate_overall(sample_df):
    call = make_tool_call(
        "aggregate_data",
        {
            "target_column": "Sales",
            "operation": "sum"
        }
    )
    result = execute_tool(sample_df, call)
    assert len(result) == 1
    assert result[0]["result"] == 3300


def test_execute_tool_aggregate_fallback_from_group_column(sample_df):
    call = make_tool_call(
        "aggregate_data",
        {
            "group_column": "Sales",
            "operation": "sum"
        }
    )
    result = execute_tool(sample_df, call)
    assert len(result) == 1
    assert result[0]["result"] == 3300


def test_execute_tool_invalid_target_column(sample_df):
    call = make_tool_call(
        "aggregate_data",
        {
            "target_column": "UnknownCol",
            "operation": "sum"
        }
    )
    with pytest.raises(ValueError):
        execute_tool(sample_df, call)


def test_analyze_dataset_multi_metric_sales_and_profit(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [
                {
                    "tool": "aggregate_data",
                    "arguments": {"target_column": "Sales", "operation": "sum"},
                    "results": [{"result": 3300.0}]
                },
                {
                    "tool": "aggregate_data",
                    "arguments": {"target_column": "Profit", "operation": "sum"},
                    "results": [{"result": 780.0}]
                }
            ],
            "tool_calls_count": 2,
            "final_message": "Total sales is 3,300.00 and total profit is 780.00.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    response = analyze_dataset(
        sample_df,
        "What are the total sales and total profit in this dataset?"
    )

    assert len(response["tool_results"]) == 2
    assert all(r["tool"] == "aggregate_data" for r in response["tool_results"])
    assert "Sales" in response["summary"]
    assert "Profit" in response["summary"]
    assert "3,300" in response["summary"]
    assert "780" in response["summary"]
    assert len(response["key_findings"]) >= 2
    assert any("Sales" in f for f in response["key_findings"])
    assert any("Profit" in f for f in response["key_findings"])
    assert response["stop_reason"] == "completed"


def test_analyze_dataset_multi_metric_average_sales_and_profit(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [
                {
                    "tool": "aggregate_data",
                    "arguments": {"target_column": "Sales", "operation": "mean"},
                    "results": [{"result": 660.0}]
                },
                {
                    "tool": "aggregate_data",
                    "arguments": {"target_column": "Profit", "operation": "mean"},
                    "results": [{"result": 156.0}]
                }
            ],
            "tool_calls_count": 2,
            "final_message": "Average sales is 660.00 and average profit is 156.00.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    response = analyze_dataset(
        sample_df,
        "What are the average sales and average profit in this dataset?"
    )

    assert len(response["tool_results"]) == 2
    assert all(r["tool"] == "aggregate_data" for r in response["tool_results"])
    assert "Sales" in response["summary"]
    assert "Profit" in response["summary"]
    assert "660" in response["summary"]
    assert "156" in response["summary"]
    assert len(response["key_findings"]) >= 2
    assert any("Sales" in f for f in response["key_findings"])
    assert any("Profit" in f for f in response["key_findings"])
    assert response["stop_reason"] == "completed"


def test_analyze_dataset_single_metric_overall(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [
                {
                    "tool": "aggregate_data",
                    "arguments": {"target_column": "Sales", "operation": "sum"},
                    "results": [{"result": 3300.0}]
                }
            ],
            "tool_calls_count": 1,
            "final_message": "The total Sales is 3,300.00.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    response = analyze_dataset(
        sample_df,
        "What is the total sales in this dataset?"
    )

    assert response["selected_tool"] == "aggregate_data"
    assert len(response["tool_results"]) == 1
    assert "Sales" in response["summary"]
    assert "3,300" in response["summary"]
    assert response["results"] == [{"result": 3300.0}]
    assert response["stop_reason"] == "completed"


def test_analyze_dataset_invalid_column_handling(monkeypatch, sample_df):
    def fake_run_manager(*args, **kwargs):
        return {
            "tool_results": [],
            "tool_calls_count": 1,
            "final_message": "It seems there was an error with the target column. Could you please specify the correct column name for revenue?",
            "stop_reason": "completed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    with pytest.raises(ValueError) as excinfo:
        analyze_dataset(sample_df, "What is the total revenue?")

    assert "Could you please specify the correct column name" in str(excinfo.value)


def test_analyze_dataset_multi_turn_aggregation(monkeypatch, sample_df):
    captured_kwargs = {}

    def fake_run_manager(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return {
            "tool_results": [
                {
                    "tool": "aggregate_data",
                    "arguments": {"target_column": "Profit", "operation": "sum"},
                    "results": [{"result": 780.0}]
                }
            ],
            "tool_calls_count": 1,
            "final_message": "The total Profit is 780.00.",
            "stop_reason": "completed",
            "conversation_history": []
        }

    monkeypatch.setattr("app.agent.run_manager", fake_run_manager)

    history = [
        {"role": "user", "content": "What is the total sales?"},
        {"role": "assistant", "content": "The total Sales is 3,300.00."}
    ]

    response = analyze_dataset(
        sample_df,
        "And what is the total profit?",
        conversation_history=history
    )

    assert captured_kwargs.get("conversation_history") == history
    assert response["selected_tool"] == "aggregate_data"
    assert "Profit" in response["summary"]
    assert "780" in response["summary"]


def test_create_tools_aggregate_data_uses_dynamic_schema_descriptions():
    df = pd.DataFrame({
        "product_category": ["Apparel", "Books", "Electronics", "Home"],
        "order_amount": [270.75, 181.5, 2048.5, 390.25],
        "units_sold": [5, 8, 12, 6]
    })

    tools = create_tools(df)
    agg_tool = next(
        t for t in tools if t["function"]["name"] == "aggregate_data"
    )
    props = agg_tool["function"]["parameters"]["properties"]

    # Preserves schema structure and enum compatibility (e.g. count on any column)
    assert set(props["target_column"]["enum"]) == {"product_category", "order_amount", "units_sold"}
    assert set(props["group_column"]["enum"]) == {"product_category", "order_amount", "units_sold"}
    assert props["operation"]["enum"] == ["mean", "sum", "min", "max", "count"]

    # Uses actual dataset column names instead of hardcoded Superstore examples
    assert "order_amount" in props["target_column"]["description"]
    assert "units_sold" in props["target_column"]["description"]
    assert "product_category" in props["group_column"]["description"]
    assert "Sales, Profit" not in props["target_column"]["description"]
    assert "Region, Category" not in props["group_column"]["description"]


def test_execute_tool_simple_and_grouped_sum_aggregation():
    df = pd.DataFrame({
        "product_category": ["Apparel", "Books", "Electronics", "Electronics", "Home"],
        "order_amount": [270.75, 181.5, 1000.0, 1048.5, 390.25]
    })

    simple_res = execute_tool(
        df,
        make_tool_call("aggregate_data", {"target_column": "order_amount", "operation": "sum"})
    )
    assert simple_res == [{"result": pytest.approx(2891.0)}]

    grouped_res = execute_tool(
        df,
        make_tool_call(
            "aggregate_data",
            {"group_column": "product_category", "target_column": "order_amount", "operation": "sum"}
        )
    )
    totals = {row["product_category"]: row["result"] for row in grouped_res}
    assert totals == {
        "Apparel": pytest.approx(270.75),
        "Books": pytest.approx(181.5),
        "Electronics": pytest.approx(2048.5),
        "Home": pytest.approx(390.25)
    }


def test_analyze_dataset_grouped_sum_selects_highest_group(monkeypatch):
    df = pd.DataFrame({
        "product_category": ["Apparel", "Books", "Electronics", "Electronics", "Home"],
        "order_amount": [270.75, 181.5, 1000.0, 1048.5, 390.25]
    })

    responses = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "function": {
                    "name": "aggregate_data",
                    "arguments": {
                        "group_column": "product_category",
                        "target_column": "order_amount",
                        "operation": "sum"
                    }
                }
            }]
        },
        {
            "role": "assistant",
            "content": "Electronics has the highest total order_amount at 2,048.50.",
            "tool_calls": []
        }
    ]

    monkeypatch.setattr("app.manager.ask_manager", lambda messages, tools, **kw: responses.pop(0))

    response = analyze_dataset(
        df,
        "Which product category has the highest total order_amount?"
    )

    assert response["selected_tool"] == "aggregate_data"
    assert response["arguments"] == {
        "group_column": "product_category",
        "target_column": "order_amount",
        "operation": "sum"
    }
    assert "Electronics" in response["summary"]
    assert "2,048.50" in response["summary"]
    assert response["stop_reason"] == "completed"


def test_execute_tool_rejects_non_numeric_target_for_sum():
    df = pd.DataFrame({
        "product_category": ["Apparel", "Books"],
        "order_amount": [270.75, 181.5]
    })

    with pytest.raises(ValueError, match="Target column must be numerical for sum"):
        execute_tool(
            df,
            make_tool_call("aggregate_data", {"target_column": "product_category", "operation": "sum"})
        )

    # count remains valid on categorical columns
    count_res = execute_tool(
        df,
        make_tool_call("aggregate_data", {"target_column": "product_category", "operation": "count"})
    )
    assert count_res == [{"result": 2}]


def test_execute_tool_calculate_percentage_and_validation():
    df = pd.DataFrame({
        "product_category": ["Apparel", "Books", "Electronics", "Electronics", "Home"],
        "order_amount": [270.75, 181.5, 1000.0, 1048.5, 390.25]
    })

    result = execute_tool(
        df,
        make_tool_call(
            "calculate_percentage",
            {
                "group_column": "product_category",
                "target_column": "order_amount",
                "operation": "sum",
                "group_value": "Electronics"
            }
        )
    )
    assert len(result) == 1
    assert result[0]["product_category"] == "Electronics"
    assert result[0]["value"] == pytest.approx(2048.5)
    assert result[0]["overall_total"] == pytest.approx(2891.0)
    assert result[0]["percentage"] == pytest.approx(70.86)

    with pytest.raises(ValueError, match="Invalid group column"):
        execute_tool(
            df,
            make_tool_call(
                "calculate_percentage",
                {"group_column": "missing", "target_column": "order_amount"}
            )
        )


def test_analyze_dataset_multi_turn_percentage_followup(monkeypatch):
    df = pd.DataFrame({
        "product_category": ["Apparel", "Books", "Electronics", "Electronics", "Home"],
        "order_amount": [270.75, 181.5, 1000.0, 1048.5, 390.25]
    })

    seen_turn2_messages = []
    turn1_responses = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_t1_1",
                "function": {
                    "name": "aggregate_data",
                    "arguments": {
                        "group_column": "product_category",
                        "target_column": "order_amount",
                        "operation": "sum"
                    }
                }
            }]
        },
        {
            "role": "assistant",
            "content": "Electronics has the highest total order_amount at 2,048.50.",
            "tool_calls": []
        }
    ]
    turn2_responses = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_t2_1",
                "function": {
                    "name": "calculate_percentage",
                    "arguments": {
                        "group_column": "product_category",
                        "target_column": "order_amount",
                        "operation": "sum",
                        "group_value": "Electronics"
                    }
                }
            }]
        },
        {
            "role": "assistant",
            "content": "Electronics is 70.86% of the overall total order_amount.",
            "tool_calls": []
        }
    ]

    monkeypatch.setattr("app.manager.ask_manager", lambda messages, tools, **kw: turn1_responses.pop(0))
    r1 = analyze_dataset(df, "Which product category has the highest total order_amount?")

    def fake_turn2_ask(messages, tools, **kw):
        if not seen_turn2_messages:
            seen_turn2_messages.extend(messages)
        return turn2_responses.pop(0)

    monkeypatch.setattr("app.manager.ask_manager", fake_turn2_ask)
    q2 = "Using the previous result, divide Electronics' total order_amount by the overall total order_amount and multiply by 100. Show the percentage."
    r2 = analyze_dataset(df, q2, conversation_history=r1["conversation_history"])

    # Verify Turn 2 received Turn 1's assistant tool call, tool result with tool_call_id, and Turn 2's user message
    tool_msgs = [m for m in seen_turn2_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].get("tool_call_id") == "call_t1_1"
    assert seen_turn2_messages[-1] == {"role": "user", "content": q2}

    # Verify Turn 2 executed calculate_percentage and returned exact percentage rather than repeating Turn 1
    assert r2["selected_tool"] == "calculate_percentage"
    assert "70.86%" in r2["summary"]
    assert "2,891.00" in r2["summary"]
    assert r2["stop_reason"] == "completed"


def test_create_tools_deprioritizes_identifier_columns_in_group_enum():
    df = pd.DataFrame({
        "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4", "ORD-5"],
        "product_category": ["Electronics", "Books", "Home", "Electronics", "Apparel"],
        "payment_method": ["Card", "UPI", "PayPal", "Card", "UPI"],
        "order_amount": [499.5, 75.0, 200.0, 300.0, 125.0]
    })

    tools = create_tools(df)
    pct_tool = next(t for t in tools if t["function"]["name"] == "calculate_percentage")
    group_prop = pct_tool["function"]["parameters"]["properties"]["group_column"]

    # Grouping columns come first; identifier column stays allowed at the end for legitimate ID queries
    assert group_prop["enum"][:2] == ["product_category", "payment_method"]
    assert "order_id" in group_prop["enum"]
    assert group_prop["enum"].index("order_id") > group_prop["enum"].index("payment_method")
    assert "Preferred grouping columns: product_category, payment_method." in group_prop["description"]
    assert "Identifier columns" in group_prop["description"]
    assert "Electronics" in group_prop["description"]
