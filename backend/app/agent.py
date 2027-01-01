import json
import requests
import pandas as pd

from app.tools import (
    get_column_info,
    get_dataset_summary,
    filter_data,
    aggregate_data,
    calculate_percentage
)

from app.analyzer import correlation_analysis
from app.visualizer import create_visualization
from app.manager import (
    run_manager,
    is_visualization_query,
    has_valid_visualization,
    _build_dataset_schema
)
from app.response_generator import generate_multi_analysis_response
from app.llm_client import chat_completion, scrub_secrets


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"


# --------------------------------------------------
# CREATE DYNAMIC TOOL DEFINITIONS
# --------------------------------------------------

def create_tools(df):
    """Create available AI tools based on dataset columns."""

    schema = _build_dataset_schema(df)
    all_columns = schema["columns"]
    numerical_columns = schema["numerical_columns"]
    grouping_columns = schema["grouping_columns"]
    identifier_columns = schema["identifier_columns"]
    category_values = schema["category_values"]

    if not all_columns:
        raise ValueError("Dataset has no columns.")

    ordered_group_enum = (
        grouping_columns
        + [c for c in all_columns if c not in grouping_columns and c not in identifier_columns]
        + identifier_columns
    )
    numeric_hint = (
        f" Numerical columns: {', '.join(numerical_columns)}."
        if numerical_columns
        else " This dataset has no numerical columns."
    )
    ordered_cat_parts = []
    if grouping_columns:
        ordered_cat_parts.append(
            f"Preferred grouping columns: {', '.join(grouping_columns)}."
        )
    if category_values:
        samples_text = "; ".join(
            f"{col}=[{', '.join(vals)}]"
            for col, vals in category_values.items()
            if vals
        )
        if samples_text:
            ordered_cat_parts.append(f"Example values: {samples_text}.")
    if identifier_columns:
        ordered_cat_parts.append(
            f"Identifier columns (use only if the user explicitly asks by ID): {', '.join(identifier_columns)}."
        )
    category_hint = (" " + " ".join(ordered_cat_parts)) if ordered_cat_parts else ""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_dataset_summary",
                "description": "Get an overall dataset summary including rows, columns, missing values and duplicates.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_column_info",
                "description": "Get data types, missing values and unique values for every column.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "filter_data",
                "description": "Filter dataset rows using a column, comparison operator and value.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "column": {
                            "type": "string",
                            "enum": all_columns
                        },
                        "operator": {
                            "type": "string",
                            "enum": [
                                "eq", "ne", "gt", "gte",
                                "lt", "lte", "contains",
                                "in", "not_in",
                                "is_null", "not_null"
                            ]
                        },
                        "value": {
                            "type": [
                                "string", "number", "array", "null"
                            ]
                        }
                    },
                    "required": ["column", "operator"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "aggregate_data",
                "description": (
                    "Calculate aggregate metrics (mean, sum, min, max, count) on a target numerical column. "
                    "Optionally group by a category column. "
                    "For overall dataset totals, averages, or metrics without grouping, specify target_column and operation without group_column."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_column": {
                            "type": "string",
                            "description": (
                                "The column to aggregate. Must be numerical for mean, sum, min, and max "
                                "(count works on any column). Never put a grouping/category column here "
                                "for numeric aggregations."
                                + numeric_hint
                            ),
                            "enum": all_columns
                        },
                        "operation": {
                            "type": "string",
                            "description": "The aggregation operation to perform.",
                            "enum": [
                                "mean", "sum", "min", "max", "count"
                            ]
                        },
                        "group_column": {
                            "type": "string",
                            "description": (
                                "Optional category column to group by (for grouped totals, averages, or "
                                "highest/lowest comparisons across categories). Omit when calculating "
                                "overall dataset totals or averages."
                                + category_hint
                            ),
                            "enum": ordered_group_enum
                        }
                    },
                    "required": [
                        "target_column", "operation"
                    ]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_percentage",
                "description": (
                    "Calculate a group's percentage share of the overall total "
                    "(group total divided by overall total, multiplied by 100). "
                    "Use this for percentage, proportion, or share-of-total questions, "
                    "including follow-ups referencing a previous grouped result."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "group_column": {
                            "type": "string",
                            "description": (
                                "The categorical column defining the groups."
                                + category_hint
                            ),
                            "enum": ordered_group_enum
                        },
                        "target_column": {
                            "type": "string",
                            "description": (
                                "The column whose total or count is measured. "
                                "Must be numerical for 'sum' ('count' works on any column)."
                                + numeric_hint
                            ),
                            "enum": all_columns
                        },
                        "operation": {
                            "type": "string",
                            "description": "Additive operation used for the share calculation (defaults to 'sum').",
                            "enum": ["sum", "count"]
                        },
                        "group_value": {
                            "type": ["string", "null"],
                            "description": (
                                "Specific category or group value mentioned by the user "
                                "(must match a value in group_column). Omit only when asking "
                                "for percentages across all groups."
                            )
                        }
                    },
                    "required": ["group_column", "target_column"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "correlation_analysis",
                "description": "Calculate correlations between numerical dataset columns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "columns": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": numerical_columns
                            }
                        },
                        "method": {
                            "type": "string",
                            "enum": ["pearson", "spearman", "kendall"]
                        }
                    },
                    "required": ["method"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "visualize_data",
                "description": (
                    "Create a chart from the dataset. "
                    "Choose bar for category comparisons and aggregated metrics "
                    "(such as average, sum, min, max, count), "
                    "line for trends over time/categories, "
                    "histogram for single numerical distributions, "
                    "and scatter for relationships between two numerical columns. "
                    "For bar charts with aggregation, set aggregation to "
                    "'mean' (for average), 'sum' (for total), 'min', 'max', or 'count'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chart_type": {
                            "type": "string",
                            "enum": ["bar", "line", "histogram", "scatter"]
                        },
                        "x_column": {
                            "type": "string",
                            "enum": all_columns
                        },
                        "y_column": {
                            "type": ["string", "null"],
                            "enum": all_columns + [None]
                        },
                        "title": {
                            "type": ["string", "null"]
                        },
                        "aggregation": {
                            "type": ["string", "null"],
                            "enum": ["sum", "mean", "min", "max", "count", None],
                            "description": (
                                "Aggregation function for bar chart categories "
                                "(defaults to sum)."
                            )
                        }
                    },
                    "required": ["chart_type", "x_column"]
                }
            }
        }
    ]

    return tools


# --------------------------------------------------
# ASK QWEN TO SELECT A TOOL
# --------------------------------------------------

def ask_qwen(df, question, tools):
    """Send the question and dataset schema to Qwen."""

    schema = {
        "columns": df.columns.tolist(),
        "numerical_columns": df.select_dtypes(
            include="number"
        ).columns.tolist(),
        "categorical_columns": df.select_dtypes(
            include=["object", "str", "category", "bool"]
        ).columns.tolist()
    }

    messages = [
        {
            "role": "system",
            "content": (
                "You are an AI data analyst. "
                "Choose the most appropriate available Python tool. "
                "Use exact column names from the dataset. "
                "Never invent column names or results. "
                "Use only one tool per question. "
                "For visualization questions, use visualize_data. "
                "For histogram, provide only x_column. "
                "For bar, line and scatter, provide both x_column and y_column. "
                f"Dataset schema: {schema}"
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    try:
        return chat_completion(
            messages=messages,
            tools=tools,
            temperature=0.0
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not communicate with Ollama: {scrub_secrets(str(e))}"
        )


# --------------------------------------------------
# VALIDATE AND EXECUTE TOOL
# --------------------------------------------------

def execute_tool(df, tool_call):
    """Validate and execute an approved Python tool."""

    function_name = tool_call["function"]["name"]
    arguments = tool_call["function"]["arguments"]

    if not isinstance(arguments, dict):
        raise ValueError("Invalid tool arguments.")

    if function_name == "get_dataset_summary":
        return get_dataset_summary(df)

    elif function_name == "get_column_info":
        return get_column_info(df)

    elif function_name == "filter_data":

        column = arguments.get("column")
        operator = arguments.get("operator")
        value = arguments.get("value")

        if column not in df.columns:
            raise ValueError("Invalid filter column.")

        if operator not in [
            "eq", "ne", "gt", "gte", "lt", "lte",
            "contains", "in", "not_in",
            "is_null", "not_null"
        ]:
            raise ValueError("Invalid filter operator.")

        if pd.api.types.is_numeric_dtype(df[column]):
            if operator in ["in", "not_in"] and isinstance(value, list):
                value = [float(v) for v in value]
            elif operator not in ["is_null", "not_null"]:
                value = float(value)

        result_df = filter_data(
            df,
            column=column,
            operator=operator,
            value=value
        )

        return result_df.to_dict(orient="records")

    elif function_name == "aggregate_data":

        group_column = arguments.get("group_column")
        target_column = arguments.get("target_column")
        operation = arguments.get("operation")

        if target_column is None and group_column is not None:
            target_column = group_column
            group_column = None
        elif group_column == target_column:
            group_column = None

        if isinstance(target_column, list):
            if not target_column or any(c not in df.columns for c in target_column):
                raise ValueError("Invalid target column.")
        elif target_column not in df.columns:
            raise ValueError("Invalid target column.")

        if group_column is not None and group_column not in df.columns:
            raise ValueError("Invalid group column.")

        if operation not in [
            "mean", "sum", "min", "max", "count"
        ]:
            raise ValueError("Invalid aggregation operation.")

        result_df = aggregate_data(
            df,
            group_column=group_column,
            target_column=target_column,
            operation=operation
        )

        return result_df.to_dict(orient="records")

    elif function_name == "calculate_percentage":

        group_column = arguments.get("group_column")
        target_column = arguments.get("target_column")
        operation = arguments.get("operation") or "sum"
        group_value = arguments.get("group_value")

        if group_column not in df.columns:
            raise ValueError("Invalid group column.")

        if target_column not in df.columns:
            raise ValueError("Invalid target column.")

        if operation not in ["sum", "count"]:
            raise ValueError("Invalid percentage operation.")

        if group_value is not None and not isinstance(group_value, (str, int, float)):
            raise ValueError("Invalid group value.")

        result_df = calculate_percentage(
            df,
            group_column=group_column,
            target_column=target_column,
            operation=operation,
            group_value=group_value
        )

        return result_df.to_dict(orient="records")

    elif function_name == "correlation_analysis":

        columns = arguments.get("columns")
        method = arguments.get("method", "pearson")

        if method not in ["pearson", "spearman", "kendall"]:
            raise ValueError("Invalid correlation method.")

        numerical_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if columns is not None:

            if not isinstance(columns, list):
                raise ValueError("Columns must be a list.")

            if any(column not in numerical_columns for column in columns):
                raise ValueError("Invalid numerical column.")

            if len(columns) < 2:
                raise ValueError(
                    "At least two numerical columns are required."
                )

        elif len(numerical_columns) < 2:
            raise ValueError(
                "At least two numerical columns are required."
            )

        result_df = correlation_analysis(
            df,
            columns=columns,
            method=method
        )

        return result_df.to_dict()

    elif function_name == "visualize_data":

        chart_type = arguments.get("chart_type")
        x_column = arguments.get("x_column")
        y_column = arguments.get("y_column")
        title = arguments.get("title")
        aggregation = arguments.get("aggregation") or "sum"

        if chart_type not in [
            "bar", "line", "histogram", "scatter"
        ]:
            raise ValueError("Invalid chart type.")

        if x_column not in df.columns:
            raise ValueError("Invalid x column.")

        if y_column is not None and y_column not in df.columns:
            raise ValueError("Invalid y column.")

        if chart_type in ["bar", "line", "scatter"]:

            if y_column is None:
                raise ValueError(
                    f"{chart_type} chart requires a y column."
                )

            if not pd.api.types.is_numeric_dtype(df[y_column]):
                raise ValueError(
                    "The y column must be numerical for this chart."
                )

        if chart_type == "histogram":

            if not pd.api.types.is_numeric_dtype(df[x_column]):
                raise ValueError(
                    "Histogram requires a numerical x column."
                )

        if chart_type == "scatter":

            if not pd.api.types.is_numeric_dtype(df[x_column]):
                raise ValueError(
                    "Scatter chart requires a numerical x column."
                )

        fig = create_visualization(
            df,
            chart_type=chart_type,
            x_column=x_column,
            y_column=y_column,
            title=title,
            aggregation=aggregation
        )

        figure_data = json.loads(fig.to_json())

        return {
            "chart_type": chart_type,
            "x_column": x_column,
            "y_column": y_column,
            "title": title,
            "aggregation": aggregation if chart_type == "bar" else None,
            "figure": figure_data
        }

    else:
        raise ValueError(
            f"Unsupported tool: {function_name}"
        )


# --------------------------------------------------
# MAIN DATASET ANALYSIS FUNCTION
# --------------------------------------------------


def analyze_dataset(
    df,
    question,
    conversation_history=None,
    session_config=None
):
    """
    Complete multi-step AI agent workflow:

    1. Validate the dataset and question.
    2. Create available tools dynamically.
    3. Let the Manager Agent select and execute tools.
    4. Collect results from all executed tools.
    5. Generate one structured response.
    6. Return the complete analysis.
    """

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # Create the six approved tools dynamically.
    tools = create_tools(df)

    # Let the Manager Agent execute multiple tools.
    manager_result = run_manager(
        df=df,
        question=question,
        tools=tools,
        tool_executor=execute_tool,
        conversation_history=conversation_history,
        session_config=session_config
    )

    tool_results = manager_result["tool_results"]

    if not tool_results:
        error_msg = (
            manager_result.get("final_message")
            or "The AI could not execute any valid analysis tools."
        )
        raise ValueError(error_msg)

    if is_visualization_query(question) and not has_valid_visualization(tool_results):
        error_msg = (
            manager_result.get("final_message")
            or "The requested visualization could not be generated."
        )
        raise ValueError(error_msg)

    # Generate one response from all collected results.
    explanation = generate_multi_analysis_response(
        question=question,
        tool_results=tool_results,
        final_message=manager_result["final_message"],
        session_config=session_config
    )

    # Preserve the original single-tool response fields
    # when only one tool was executed.
    single_tool = len(tool_results) == 1

    return {
        "question": question,
        "selected_tool": (
            tool_results[0]["tool"] if single_tool else None
        ),
        "arguments": (
            tool_results[0]["arguments"] if single_tool else None
        ),
        "summary": explanation["summary"],
        "key_findings": explanation["key_findings"],
        "results": (
            tool_results[0]["results"] if single_tool else None
        ),
        "tool_results": tool_results,
        "tool_calls_count": manager_result["tool_calls_count"],
        "stop_reason": manager_result["stop_reason"],
        "conversation_history": manager_result["conversation_history"]
    }
