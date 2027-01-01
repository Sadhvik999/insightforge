import json
import re
import requests
from app.llm_client import chat_completion, scrub_secrets

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"
MAX_TOOL_CALLS = 5


def ask_manager(messages, tools, **kwargs):
    """Ask AI provider what to do next using conversation history."""
    session_config = kwargs.get("session_config")
    try:
        return chat_completion(
            messages=messages,
            tools=tools,
            temperature=0.0,
            session_config=session_config
        )
    except Exception as e:
        secret = session_config.get("api_key") if isinstance(session_config, dict) else None
        raise RuntimeError(
            f"Manager could not communicate with AI provider: {scrub_secrets(str(e), secret)}"
        )
CONVERSATIONAL_GREETINGS = {
    "hello", "hi", "hey", "greetings", "thanks", "thank you", "bye", "goodbye", "help"
}
VISUALIZATION_WORDS = (
    r"\b(chart|charts|plot|plots|scatterplot|scatterplots|graph|graphs|"
    r"histogram|histograms|visualize|visualization|visualizations|"
    r"visualise|visualisation|visualisations)\b"
)
VISUALIZATION_PATTERN = re.compile(VISUALIZATION_WORDS, re.IGNORECASE)
NEGATION_PATTERN = re.compile(
    r"\b(don'?t|do not|never|no|without|skip|avoid)\b[^,.?!;]*" + VISUALIZATION_WORDS,
    re.IGNORECASE
)
EXISTING_VIZ_PATTERN = re.compile(
    r"\b(explain|describe|interpret|summarize|clarify|understand|walk through|tell me about|what does|what do)\b[^.?!;]*"
    r"\b(the|this|that|these|those|previous|last|earlier|above|existing|prior|created)?\s*"
    + VISUALIZATION_WORDS,
    re.IGNORECASE
)
INSTRUCTIONAL_PATTERN = re.compile(
    r"\b(how\s+(?:to|do|can|would|should)|(?:explain|describe|tell\s+me|show\s+me)\s+how)\b[^.?!;]*"
    r"\b(create|make|draw|generate|build|plot|visualize|visualise|chart)\b",
    re.IGNORECASE
)
CREATION_PATTERN = re.compile(
    r"\b(create|make|draw|generate|build)\b[^.?!;,]*" + VISUALIZATION_WORDS
    + r"|\b(show|display)\b[^.?!;,]*\b(as|in)\b[^.?!;,]*" + VISUALIZATION_WORDS
    + r"|(?<!\bthe\s)(?<!\bthis\s)(?<!\bthat\s)(?<!\ba\s)(?<!\ban\s)\b(show|display)\b\s+(me\s+|us\s+)?(a\s+|an\s+|the\s+)?([A-Za-z0-9_-]+\s+)?" + VISUALIZATION_WORDS
    + r"|(?<!\bthe\s)(?<!\bthis\s)(?<!\bthat\s)(?<!\ba\s)(?<!\ban\s)(?<!\bmy\s)(?<!\byour\s)(?<!\bour\s)(?<!\bprevious\s)(?<!\blast\s)(?<!\bearlier\s)(?<!\bprior\s)\b(plot|visualize|visualise|chart)\s+(?!above\b|below\b|again\b|here\b|is\b|was\b|are\b|were\b|looks\b|seems\b|shows\b|has\b|had\b)[A-Za-z0-9_]+",
    re.IGNORECASE
)
ANALYTICAL_COMMAND_PATTERN = re.compile(
    r"\b(calculate|compute|find|determine)\b[^.?!;]*\b(average|mean|sum|total|median|min|minimum|max|maximum|count|correlation|summary|statistics|metrics|table)\b|"
    r"\bwhat (is|are) the\b[^.?!;]*\b(average|mean|sum|total|median|min|max|count|correlation|summary|numbers)\b",
    re.IGNORECASE
)
def is_conversational_query(question):
    """
    Check if a question is an ordinary conversational greeting or pleasantry
    rather than an analytical or visualization request.
    """
    if not isinstance(question, str):
        return False
    return question.strip().lower().rstrip("!?.") in CONVERSATIONAL_GREETINGS
def is_visualization_query(question):
    """
    Check if a question explicitly requests creating a chart, plot, graph, or visualization.
    Excludes questions that negate visualization (e.g. "Don't create a chart"),
    refer to existing visualizations without asking for a new one (e.g. "Explain the previous chart"),
    or ask instructional questions (e.g. "Explain how to create a chart").
    Requires explicit creation intent rather than the mere presence of a visualization keyword.
    """
    if not isinstance(question, str):
        return False

    if not VISUALIZATION_PATTERN.search(question):
        return False

    if INSTRUCTIONAL_PATTERN.search(question):
        return False

    if EXISTING_VIZ_PATTERN.search(question) and not CREATION_PATTERN.search(question):
        return False

    cleaned = NEGATION_PATTERN.sub("", question)

    if not VISUALIZATION_PATTERN.search(cleaned):
        return False

    return bool(CREATION_PATTERN.search(cleaned))
def is_compound_query(question):
    """
    Check if a question requests both an analytical/numerical calculation
    and a visualization (e.g. "Calculate average Profit by Category and create a bar chart").
    """
    if not isinstance(question, str):
        return False

    if not is_visualization_query(question):
        return False

    return bool(ANALYTICAL_COMMAND_PATTERN.search(question))
def is_valid_visualization_result(result):
    """
    Validate that a visualization result or figure dictionary represents
    a valid Plotly figure with a non-empty data list containing valid trace dictionaries.
    """
    if not isinstance(result, dict):
        return False

    if "figure" in result:
        figure = result.get("figure")
    elif "data" in result:
        figure = result
    else:
        return False

    if not isinstance(figure, dict) or not figure:
        return False

    data = figure.get("data")
    if not isinstance(data, list) or not data:
        return False

    return all(isinstance(trace, dict) and bool(trace) for trace in data)
def has_valid_visualization(tool_results):
    """
    Check whether tool_results contains at least one valid visualization.
    """
    if not isinstance(tool_results, list):
        return False

    return any(
        isinstance(result, dict)
        and result.get("tool") == "visualize_data"
        and (
            is_valid_visualization_result(result.get("results"))
            or is_valid_visualization_result(result.get("result"))
        )
        for result in tool_results
    )
def is_plotly_figure(val, parent=None):
    """
    Check whether a value represents a Plotly figure payload
    (either valid or failed/empty) as opposed to an unrelated field named 'figure'.
    """
    if is_valid_visualization_result({"figure": val}):
        return True

    if isinstance(val, dict):
        if "data" in val or "layout" in val or "frames" in val:
            return True
        if isinstance(parent, dict) and ("chart_type" in parent or parent.get("tool") == "visualize_data"):
            return True

    if val is None and isinstance(parent, dict) and ("chart_type" in parent or parent.get("tool") == "visualize_data"):
        return True

    return False
def _sanitize_recursive(item):
    """
    Recursively remove raw Plotly figure dictionaries from dictionaries and lists.
    When a 'figure' key is found and its value is a Plotly figure, chart_status is
    added to its parent dictionary and the figure payload is removed.
    Preserves unrelated fields named 'figure' whose values are not Plotly figure objects.
    Preserves unrelated data and does not mutate the original input.
    """
    if isinstance(item, dict):
        has_fig_key = "figure" in item
        is_plotly = has_fig_key and is_plotly_figure(item["figure"], item)
        valid_figure = is_valid_visualization_result({"figure": item["figure"]}) if is_plotly else False

        new_dict = {}
        for k, v in item.items():
            if k == "figure" and is_plotly:
                continue
            new_dict[k] = _sanitize_recursive(v)

        if is_plotly:
            new_dict["chart_status"] = (
                "Visualization generated successfully."
                if valid_figure
                else "Visualization generation failed."
            )
        return new_dict
    elif isinstance(item, list):
        return [_sanitize_recursive(elem) for elem in item]
    else:
        return item
def sanitize_tool_payload(content):
    """
    Remove raw Plotly figures before passing tool output to the LLM.
    Recursively processes dictionaries and lists.
    Add chart_status at the appropriate parent level when a figure is found.
    Only report success when the figure is valid.
    Preserves unrelated data and does not mutate the original input.
    """
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return content

        if isinstance(parsed, (dict, list)):
            sanitized = _sanitize_recursive(parsed)
            return json.dumps(sanitized, default=str)
        return content

    if isinstance(content, (dict, list)):
        sanitized = _sanitize_recursive(content)
        return json.dumps(sanitized, default=str)

    return json.dumps(content, default=str)

def prepare_conversation_history(conversation_history):
    """
    Format previous conversation messages for the LLM context.
    Preserves user messages, assistant tool calls, sanitized tool results,
    and final assistant messages to maintain valid tool-calling dialogue structure.
    """
    if not conversation_history:
        return []
    cleaned_history = []
    for message in conversation_history:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content", "")
        if role == "user" and content:
            cleaned_history.append({
                "role": "user",
                "content": content
            })
        elif role == "assistant":
            tool_calls = message.get("tool_calls")
            if tool_calls:
                cleaned_history.append({
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": tool_calls
                })
            elif content:
                cleaned_history.append({
                    "role": "assistant",
                    "content": content
                })
        elif role == "tool":
            sanitized_content = sanitize_tool_payload(content)
            tool_entry = {
                "role": "tool",
                "content": sanitized_content
            }
            if "tool_name" in message:
                tool_entry["tool_name"] = message["tool_name"]
            if "tool_call_id" in message:
                tool_entry["tool_call_id"] = message["tool_call_id"]
            cleaned_history.append(tool_entry)
    return cleaned_history
IDENTIFIER_TOKEN_PATTERN = re.compile(
    r"(?:^|[\s_-])(?:id|identifier|uuid|guid|pk|fk|ssn|ein|tin|zip|zipcode|postal|postcode|phone|phonenumber|mobile|fax|tel|email)(?:$|[\s_-])",
    re.IGNORECASE
)
IDENTIFIER_COMPOUND_PATTERN = re.compile(
    r"(?:zip\s*code|postal\s*code|phone\s*number|serial\s*number|account\s*number|tracking\s*number)",
    re.IGNORECASE
)
CAMEL_IDENTIFIER_PATTERN = re.compile(r"(?:[a-z0-9]Id|[a-z]ID|_id|-id)$")

MAX_CATEGORY_CARDINALITY_FOR_SAMPLES = 20
MAX_SAMPLE_VALUES_PER_COLUMN = 10
MAX_SAMPLE_VALUE_LENGTH = 40


def is_identifier_column(column_name, series=None, row_count=0):
    """
    Generically detect identifier-like categorical columns by column name
    (aligned with frontend suggestedQuestions.js) or unique-per-row cardinality.
    """
    name = str(column_name).strip()
    if (
        IDENTIFIER_TOKEN_PATTERN.search(name)
        or IDENTIFIER_COMPOUND_PATTERN.search(name)
        or CAMEL_IDENTIFIER_PATTERN.search(name)
    ):
        return True

    if series is not None and row_count >= 5:
        try:
            nunique = int(series.nunique(dropna=True))
            if nunique == row_count:
                return True
        except Exception:
            pass

    return False


def _build_dataset_schema(df):
    """
    Extract dynamic column type metadata from the active DataFrame.
    Separates non-identifier grouping columns from identifier columns and
    includes bounded sample values for low-cardinality grouping columns so
    models can match mentioned category values to the right column.
    """
    try:
        all_columns = df.columns.tolist()
        numerical_columns = df.select_dtypes(include="number").columns.tolist()
        categorical_columns = df.select_dtypes(
            include=["object", "str", "category", "bool"]
        ).columns.tolist()
        row_count = len(df)
    except Exception:
        return {
            "columns": [],
            "numerical_columns": [],
            "categorical_columns": [],
            "grouping_columns": [],
            "identifier_columns": [],
            "category_values": {}
        }

    grouping_columns = []
    identifier_columns = []
    category_values = {}

    for col in categorical_columns:
        series = df[col]
        if is_identifier_column(col, series=series, row_count=row_count):
            identifier_columns.append(col)
        else:
            grouping_columns.append(col)
            try:
                nunique = int(series.nunique(dropna=True))
                if 1 <= nunique <= MAX_CATEGORY_CARDINALITY_FOR_SAMPLES:
                    raw_vals = series.dropna().unique()[:MAX_SAMPLE_VALUES_PER_COLUMN]
                    category_values[col] = [
                        str(v).strip()[:MAX_SAMPLE_VALUE_LENGTH]
                        for v in raw_vals
                        if str(v).strip()
                    ]
            except Exception:
                pass

    return {
        "columns": all_columns,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "grouping_columns": grouping_columns,
        "identifier_columns": identifier_columns,
        "category_values": category_values
    }


def _question_mentions_column(question, column_name):
    """Return True if the user question explicitly mentions a column name (exact or space-separated)."""
    if not isinstance(question, str) or not column_name:
        return False
    q_lower = question.lower()
    raw = str(column_name).strip().lower()
    spaced = re.sub(r"[_-]+", " ", raw)
    return (
        bool(re.search(rf"\b{re.escape(raw)}\b", q_lower))
        or bool(re.search(rf"\b{re.escape(spaced)}\b", q_lower))
    )


def _match_unique_category_in_question(question, schema):
    """
    Find a single unambiguous (grouping_column, value) pair from low-cardinality
    non-identifier grouping columns explicitly mentioned in the question.
    Returns None if zero or multiple candidates match.
    """
    if not isinstance(question, str) or not question.strip():
        return None
    matches = []
    seen = set()
    for col, values in schema.get("category_values", {}).items():
        if col not in schema.get("grouping_columns", []):
            continue
        for val in values:
            val_str = str(val).strip()
            if len(val_str) < 2:
                continue
            if re.search(rf"(?<!\w){re.escape(val_str)}(?!\w)", question, re.IGNORECASE):
                key = (col, val_str.lower())
                if key not in seen:
                    seen.add(key)
                    matches.append((col, val_str))
    return matches[0] if len(matches) == 1 else None


def _build_percentage_identifier_error_hint(arguments, question, schema):
    """
    Detect when calculate_percentage picks an identifier column with no group_value
    even though the user did not ask about that identifier column and instead named
    a unique value from a non-identifier grouping column.
    Returns a generic actionable hint string, or None when the call is legitimate.
    """
    group_col = arguments.get("group_column")
    group_value = arguments.get("group_value")
    if group_value is not None:
        return None
    if group_col not in schema.get("identifier_columns", []):
        return None
    if _question_mentions_column(question, group_col):
        return None

    matched = _match_unique_category_in_question(question, schema)
    if matched is None:
        return None

    matched_col, matched_val = matched
    return (
        f"'{group_col}' is an identifier column and no group_value was provided, "
        f"but the question refers to '{matched_val}' in grouping column '{matched_col}'. "
        f"Call calculate_percentage with group_column='{matched_col}' and "
        f"group_value='{matched_val}' (keeping target_column and operation)."
    )


def _build_aggregate_target_error_hint(arguments, error_message, schema):
    """
    Build a generic, actionable retry hint when aggregate_data receives a
    non-numerical target_column for a numeric operation.
    """
    if not str(error_message).startswith("Target column must be numerical for "):
        return None

    numerical_columns = schema.get("numerical_columns", [])
    categorical_columns = schema.get("categorical_columns", [])
    bad_target = arguments.get("target_column")
    operation = arguments.get("operation") or "aggregation"

    if not numerical_columns:
        return (
            f"This dataset has no numerical columns for '{operation}'. "
            "Use operation='count' or explain that no numerical column is available."
        )

    num_list = ", ".join(numerical_columns)
    cat_list = ", ".join(categorical_columns)
    group_guidance = (
        f"set group_column to '{bad_target}'"
        if isinstance(bad_target, str) and bad_target in categorical_columns
        else (
            f"set group_column to a categorical column ({cat_list})"
            if categorical_columns
            else "omit group_column for an overall metric"
        )
    )
    return (
        f"'{bad_target}' is not numerical and cannot be used as target_column for '{operation}'. "
        f"For grouped or ranking questions, {group_guidance} and set target_column to a numerical "
        f"column ({num_list}). Retry aggregate_data with the corrected arguments."
    )


def run_manager(
    df,
    question,
    tools,
    tool_executor,
    max_tool_calls=MAX_TOOL_CALLS,
    conversation_history=None,
    session_config=None
):
    """
    Coordinate multiple approved Python tool executions.
    """
    if (
        not isinstance(max_tool_calls, int)
        or isinstance(max_tool_calls, bool)
        or max_tool_calls < 1
    ):
        raise ValueError(
            "Maximum tool calls must be a positive integer."
        )
    dataset_schema = _build_dataset_schema(df)
    system_message = {
        "role": "system",
        "content": (
            "You are the Manager Agent of an AI data analyst. "
            "You MUST use an available Python tool for every "
            "new analytical question and every visualization, chart, or plot request, "
            "including all follow-up turns. Never answer an analysis or visualization "
            "request using only conversation history or text alone. "
            "For visualization requests, you MUST call the visualize_data tool. "
            "visualize_data performs category aggregations (mean, sum, min, max, count) "
            "directly via its aggregation parameter. "
            "When the user explicitly asks for both numerical analysis/calculation and a chart "
            "(e.g. calculate values and create a chart), you MUST execute the appropriate "
            "analytical tool and also call visualize_data. "
            "When the user asks for multiple numerical metrics (such as total sales and total profit, "
            "or average sales and average profit), you MUST execute aggregate_data for each requested metric. "
            "For grouped or ranking questions asking which category/group has the highest or lowest "
            "total, average, min, or max of a metric, call aggregate_data with group_column set to the "
            "categorical column and target_column set to the numerical column. "
            "Never pass a categorical column as target_column for sum, mean, min, or max. "
            "For percentage, share-of-total, or follow-up questions asking to divide a group's total or count "
            "by the overall total and multiply by 100, call calculate_percentage with group_column, "
            "target_column, operation ('sum' or 'count'), and optional group_value instead of repeating aggregate_data. "
            "When choosing group_column, prefer grouping_columns and match any mentioned value against "
            "category_values to select the right column and set group_value; use identifier_columns only "
            "when the user explicitly asks about an identifier value or per-ID breakdown. "
            f"Dataset schema: {json.dumps(dataset_schema)}. "
            "You are strictly prohibited from stating or claiming that a chart, plot, "
            "or calculation was created or completed unless the corresponding tool "
            "was actually executed during the current turn. "
            "Use previous conversation context to understand references "
            "such as 'it', 'that', or 'those'. "
            "Previous Python tool results are evidence, but you "
            "must execute a fresh tool call for the current question. "
            "Identify every separate task requested by the user. "
            "Complete every requested task before providing a final answer. "
            "If the user requests both an overall dataset summary "
            "and column-level information, you MUST call "
            "get_dataset_summary and get_column_info. "
            "Execute one tool at a time and examine its result "
            "before deciding which tool to call next. "
            "Do not stop after completing only one part of a "
            "multi-part request. "
            "Never invent columns or numerical results. "
            "Python tool results are the source of truth. "
            "Do not repeat identical tool calls within the current request. "
            "When enough evidence is collected, stop calling tools "
            "and provide a concise final answer. "
            "Never generate or execute Python code."
        )
    }
    previous_history = prepare_conversation_history(
        conversation_history
    )
    messages = [
        system_message,
        *previous_history,
        {
            "role": "user",
            "content": question
        }
    ]
    tool_results = []
    executed_calls = set()
    tool_count = 0
    final_message = None
    limit_reached = False
    retries = 0
    max_retries = 1
    pending_retry_hint = None


    # Intent-aware tool selection
    visualization_requested = is_visualization_query(question)
    compound_requested = is_compound_query(question)

    if visualization_requested and not compound_requested:
        active_tools = [
            tool for tool in tools
            if tool.get("function", {}).get("name") == "visualize_data"
        ]
    else:
        active_tools = tools

    # Fallback if the visualization tool is unavailable
    if not active_tools:
        active_tools = tools
    while tool_count < max_tool_calls:
        try:
            if session_config is not None:
                message = ask_manager(
                    messages,
                    active_tools,
                    session_config=session_config
                )
            else:
                message = ask_manager(
                    messages,
                    active_tools
                )
        except TypeError:
            message = ask_manager(
                messages,
                active_tools
            )
        tool_calls = message.get("tool_calls", [])
        if not tool_calls:
            # Check if this is a zero-tool text response for an analytical/visualization request
            if active_tools and tool_count == 0 and not is_conversational_query(question):
                if retries < max_retries:
                    retries += 1
                    messages.append(message)
                    if compound_requested:
                        nudge_content = (
                            "You have not executed any tool yet. You MUST execute the appropriate "
                            "analysis tool to perform the calculation and also call visualize_data "
                            "to generate the chart. Execute the tools now."
                        )
                    elif visualization_requested:
                        nudge_content = (
                            "You have not executed any tool yet. You MUST call visualize_data "
                            "to generate the requested chart. Execute visualize_data now."
                        )
                    else:
                        nudge_content = (
                            "You have not executed any tool yet. You MUST execute an available "
                            "Python tool to answer this question or generate this chart. "
                            "Execute the appropriate tool now."
                        )
                    messages.append({
                        "role": "user",
                        "content": nudge_content
                    })
                    continue
                # Retry limit reached without any tool executed
                messages.append(message)
                final_message = "The AI could not execute any valid analysis tools."
                break
            if (
                active_tools
                and not tool_results
                and pending_retry_hint
                and retries < max_retries
            ):
                retries += 1
                nudge = pending_retry_hint
                pending_retry_hint = None
                messages.append(message)
                messages.append({
                    "role": "user",
                    "content": (
                        f"Do not ask the user to retry. {nudge}"
                    )
                })
                continue
            final_message = message.get("content", "")
            messages.append(message)
            break
        # Preserve the assistant's tool-call message.
        messages.append(message)
        for tool_call in tool_calls:
            function = tool_call.get("function", {})
            function_name = function.get("name")
            arguments = function.get("arguments", {})
            if tool_count >= max_tool_calls:
                limit_reached = True
                break
            tool_count += 1
            if not isinstance(arguments, dict):
                raise ValueError("Invalid tool arguments.")
            call_signature = json.dumps(
                {
                    "tool": function_name,
                    "arguments": arguments
                },
                sort_keys=True,
                default=str
            )
            if call_signature in executed_calls:
                tool_output = {
                    "success": False,
                    "error": "Duplicate tool call rejected."
                }
            else:
                executed_calls.add(call_signature)
                try:
                    id_hint = (
                        _build_percentage_identifier_error_hint(arguments, question, dataset_schema)
                        if function_name == "calculate_percentage"
                        else None
                    )
                    if id_hint:
                        tool_output = {
                            "success": False,
                            "error": (
                                f"Identifier column '{arguments.get('group_column')}' "
                                "selected without group_value for a category-level percentage question."
                            ),
                            "hint": id_hint
                        }
                        pending_retry_hint = id_hint
                    else:
                        result = tool_executor(
                            df,
                            tool_call
                        )
                        if function_name == "visualize_data" and not is_valid_visualization_result(result):
                            tool_output = {
                                "success": False,
                                "error": "Visualization failed: figure was missing or empty."
                            }
                        else:
                            tool_output = {
                                "success": True,
                                "result": result
                            }
                            tool_results.append({
                                "tool": function_name,
                                "arguments": arguments,
                                "results": result
                            })
                            pending_retry_hint = None
                except (ValueError, TypeError, KeyError) as e:
                    tool_output = {
                        "success": False,
                        "error": str(e)
                    }
                    if function_name == "aggregate_data":
                        hint = _build_aggregate_target_error_hint(
                            arguments,
                            str(e),
                            dataset_schema
                        )
                        if hint:
                            tool_output["hint"] = hint
                            pending_retry_hint = hint
            llm_tool_output = _sanitize_recursive(tool_output)
            if function_name == "aggregate_data" and isinstance(tool_output.get("result"), list):
                target_col = arguments.get("target_column") or arguments.get("group_column")
                if isinstance(target_col, str):
                    renamed_records = []
                    for row in tool_output["result"]:
                        if isinstance(row, dict) and "result" in row:
                            new_row = row.copy()
                            new_row[target_col] = new_row.pop("result")
                            renamed_records.append(new_row)
                        else:
                            renamed_records.append(row)
                    llm_tool_output = {
                        "success": tool_output.get("success", True),
                        "result": renamed_records
                    }
                elif isinstance(target_col, list):
                    renamed_records = []
                    for row in tool_output["result"]:
                        if isinstance(row, dict) and "target_column" in row and "result" in row:
                            renamed_records.append({row["target_column"]: row["result"]})
                        else:
                            renamed_records.append(row)
                    llm_tool_output = {
                        "success": tool_output.get("success", True),
                        "result": renamed_records
                    }
            tool_message = {
                "role": "tool",
                "tool_name": function_name,
                "content": json.dumps(
                    llm_tool_output,
                    default=str
                )
            }
            if tool_call.get("id"):
                tool_message["tool_call_id"] = tool_call["id"]
            messages.append(tool_message)
        if limit_reached:
            break
    viz_executed = has_valid_visualization(tool_results)
    if limit_reached:
        stop_reason = "max_tool_calls_reached"
    elif tool_count == 0 and active_tools and not is_conversational_query(question):
        stop_reason = "zero_tools_executed"
    elif is_visualization_query(question) and not viz_executed:
        stop_reason = "visualization_failed"
        final_message = "The requested visualization could not be generated."
        if messages and messages[-1].get("role") == "assistant":
            messages[-1]["content"] = final_message
    elif final_message is not None:
        stop_reason = "completed"
    else:
        stop_reason = "max_tool_calls_reached"
    return {
        "tool_results": tool_results,
        "tool_calls_count": tool_count,
        "final_message": final_message,
        "stop_reason": stop_reason,
        "conversation_history": messages[1:]
    }
