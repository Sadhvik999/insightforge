
import json
import requests
from app.llm_client import chat_completion, scrub_secrets

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"


def generate_aggregate_response(arguments, results, question=None):
    """
    Generate mathematically reliable explanations
    for aggregation results using Python.

    Supports both highest and lowest questions, as well as
    overall single-metric and multi-metric aggregations without grouping.
    """

    if not isinstance(results, list) or not results:
        return {
            "summary": "No aggregation results were available.",
            "key_findings": []
        }

    group_column = arguments.get("group_column")
    target_column = arguments.get("target_column") or group_column
    operation = arguments.get("operation", "sum")

    def format_value(value):
        if isinstance(value, (int, float)):
            return f"{value:,.2f}"
        return str(value)

    # --------------------------------------------------
    # CASE 1: Overall aggregation (no group_column)
    # --------------------------------------------------
    if not group_column or group_column == target_column:
        op_label = "total" if operation == "sum" else ("average" if operation == "mean" else f"overall {operation}")

        # Multiple metrics in one tool result (target_column was a list)
        if len(results) > 1 and all("target_column" in r for r in results):
            summaries = []
            findings = []
            for r in results:
                col = r["target_column"]
                val = format_value(r.get("result"))
                summaries.append(f"The {op_label} {col} is {val}.")
                findings.append(f"{op_label.capitalize()} {col}: {val}.")
            return {
                "summary": " ".join(summaries),
                "key_findings": findings
            }

        selected = results[0]
        val = selected.get("result")
        if val is None and isinstance(target_column, str) and target_column in selected:
            val = selected[target_column]

        val_str = format_value(val)
        summary = f"The {op_label} {target_column} is {val_str}."
        key_findings = [f"{op_label.capitalize()} {target_column}: {val_str}."]
        return {
            "summary": summary,
            "key_findings": key_findings
        }

    # --------------------------------------------------
    # CASE 2: Grouped aggregation (existing ranking logic)
    # --------------------------------------------------
    # Determine whether the user wants the highest or lowest.
    question_text = (question or "").lower()

    lowest_keywords = [
        "lowest",
        "least",
        "minimum",
        "smallest",
        "fewest"
    ]

    highest_keywords = [
        "highest",
        "most",
        "maximum",
        "largest",
        "greatest"
    ]

    wants_lowest = any(
        keyword in question_text
        for keyword in lowest_keywords
    )

    wants_highest = any(
        keyword in question_text
        for keyword in highest_keywords
    )

    # Default to highest to preserve previous behavior.
    if wants_lowest and not wants_highest:
        ranking = "lowest"
    else:
        ranking = "highest"

    # Ignore null aggregation results while ranking.
    valid_results = [
        item for item in results
        if item.get("result") is not None
    ]

    if not valid_results:
        return {
            "summary": "No valid aggregation values were available.",
            "key_findings": []
        }

    sorted_results = sorted(
        valid_results,
        key=lambda item: item["result"],
        reverse=(ranking == "highest")
    )

    selected = sorted_results[0]

    selected_group = selected[group_column]
    selected_value = selected["result"]

    highest = max(
        valid_results,
        key=lambda item: item["result"]
    )

    lowest = min(
        valid_results,
        key=lambda item: item["result"]
    )

    summary = (
        f"{selected_group} has the {ranking} "
        f"{operation} of {target_column}, "
        f"at {format_value(selected_value)}."
    )

    key_findings = [
        (
            f"{item[group_column]} has a "
            f"{operation} of {target_column} equal to "
            f"{format_value(item['result'])}."
        )
        for item in sorted_results[:3]
    ]

    # Include the opposite extreme when there is more than one group.
    if len(valid_results) > 1:

        opposite = lowest if ranking == "highest" else highest

        opposite_ranking = (
            "lowest" if ranking == "highest" else "highest"
        )

        key_findings.append(
            f"{opposite[group_column]} has the {opposite_ranking} "
            f"{operation} of {target_column}, "
            f"at {format_value(opposite['result'])}."
        )

    return {
        "summary": summary,
        "key_findings": key_findings
    }


def generate_percentage_response(arguments, results, question=None):
    """
    Generate mathematically reliable percentage-share explanations in Python
    for calculate_percentage tool outputs.
    """
    if not isinstance(results, list) or not results:
        return {
            "summary": "No percentage results were available.",
            "key_findings": []
        }

    group_column = arguments.get("group_column")
    target_column = arguments.get("target_column")
    operation = arguments.get("operation") or "sum"
    op_label = "total" if operation == "sum" else "count"

    def fmt_num(value):
        if isinstance(value, (int, float)):
            return f"{value:,.2f}"
        return str(value)

    def fmt_pct(value):
        if isinstance(value, (int, float)):
            return f"{value:.2f}%"
        return str(value)

    # Single group returned (explicit group_value match or single-group dataset)
    if len(results) == 1:
        row = results[0]
        group_name = row.get(group_column)
        val = row.get("value")
        total = row.get("overall_total")
        pct = row.get("percentage")
        summary = (
            f"{group_name} accounts for {fmt_pct(pct)} of the {op_label} "
            f"{target_column} ({fmt_num(val)} of {fmt_num(total)})."
        )
        key_findings = [
            f"{group_name} {op_label} of {target_column}: {fmt_num(val)}.",
            f"Overall {op_label} of {target_column}: {fmt_num(total)}.",
            f"Percentage share: ({fmt_num(val)} / {fmt_num(total)}) × 100 = {fmt_pct(pct)}."
        ]
        return {
            "summary": summary,
            "key_findings": key_findings
        }

    # Multiple groups returned: highlight group referenced in question if matched,
    # otherwise highlight the highest-share group.
    sorted_results = sorted(
        results,
        key=lambda item: item.get("percentage", 0) or 0,
        reverse=True
    )
    question_lower = (question or "").lower()
    selected = next(
        (
            item for item in sorted_results
            if item.get(group_column) is not None
            and str(item.get(group_column)).strip().lower() in question_lower
        ),
        sorted_results[0]
    )

    sel_name = selected.get(group_column)
    sel_val = selected.get("value")
    sel_total = selected.get("overall_total")
    sel_pct = selected.get("percentage")

    summary = (
        f"{sel_name} accounts for {fmt_pct(sel_pct)} of the {op_label} "
        f"{target_column} ({fmt_num(sel_val)} of {fmt_num(sel_total)})."
    )
    key_findings = [
        (
            f"{item.get(group_column)} accounts for {fmt_pct(item.get('percentage'))} "
            f"of {op_label} {target_column} ({fmt_num(item.get('value'))} of "
            f"{fmt_num(item.get('overall_total'))})."
        )
        for item in sorted_results[:4]
    ]
    return {
        "summary": summary,
        "key_findings": key_findings
    }


def _generate_llm_response(question, evidence, **kwargs):
    """
    Ask the configured AI model to explain supplied evidence.
    Python remains responsible for actual calculations.
    """
    session_config = kwargs.get("session_config")

    evidence_text = json.dumps(evidence, default=str)

    max_evidence_length = 12000

    if len(evidence_text) > max_evidence_length:
        evidence_text = (
            evidence_text[:max_evidence_length]
            + "\n[Results truncated for explanation.]"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an AI data analyst. "
                "Explain the supplied Python analysis results. "
                "Do not calculate new statistics. "
                "Do not invent values, columns, or findings. "
                "Use only facts supported by the evidence. "
                "If evidence is insufficient, say so. "
                "Return valid JSON with exactly two keys: "
                "summary and key_findings. "
                "summary must be a short string. "
                "key_findings must be a list of strings. "
                "Each key finding must be a complete sentence. "
                "Do not include Markdown or extra text."
            )
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Actual Python evidence: {evidence_text}"
            )
        }
    ]

    try:
        response_msg = chat_completion(
            messages=messages,
            format_json=True,
            temperature=0.0,
            session_config=session_config
        )

        content = response_msg.get("content", "{}")
        if isinstance(content, str):
            clean_content = content.strip()
            if clean_content.startswith("```"):
                import re
                clean_content = re.sub(r"^```(?:json)?\s*", "", clean_content)
                clean_content = re.sub(r"\s*```$", "", clean_content)
            explanation = json.loads(clean_content)
        elif isinstance(content, dict):
            explanation = content
        else:
            explanation = {}

        summary = explanation.get("summary")
        key_findings = explanation.get("key_findings")

        if not isinstance(summary, str):
            raise ValueError("Invalid summary generated by AI.")

        if not isinstance(key_findings, list):
            raise ValueError("Invalid key findings generated by AI.")

        if not all(isinstance(item, str) for item in key_findings):
            raise ValueError("Key findings must contain strings.")

        return {
            "summary": summary,
            "key_findings": key_findings
        }

    except Exception as e:
        secret = session_config.get("api_key") if isinstance(session_config, dict) else None
        raise RuntimeError(
            f"Could not generate AI explanation: {scrub_secrets(str(e), secret)}"
        )


def generate_analysis_response(
    question,
    selected_tool,
    arguments,
    results,
    session_config=None
):
    """
    Generate a human-readable response for one tool.
    """

    if selected_tool == "aggregate_data":
        return generate_aggregate_response(
            arguments,
            results,
            question
        )

    if selected_tool == "calculate_percentage":
        return generate_percentage_response(
            arguments,
            results,
            question
        )

    if selected_tool == "visualize_data":
        evidence = {
            "chart_type": results.get("chart_type"),
            "x_column": results.get("x_column"),
            "y_column": results.get("y_column"),
            "title": results.get("title"),
            "note": "A chart was successfully generated."
        }
    else:
        evidence = results

    return _generate_llm_response(
        question,
        {
            "selected_tool": selected_tool,
            "arguments": arguments,
            "results": evidence
        },
        session_config=session_config
    )


def generate_multi_analysis_response(
    question,
    tool_results,
    final_message=None,
    session_config=None
):
    """
    Generate one response from multiple tool executions.

    Aggregation calculations and rankings are generated
    deterministically using Python.
    """

    if not isinstance(tool_results, list) or not tool_results:
        return {
            "summary": "No analysis results were available.",
            "key_findings": []
        }

    evidence = []
    deterministic_findings = []
    aggregation_summaries = []
    deterministic_count = 0

    for item in tool_results:
        tool_name = item.get("tool")
        arguments = item.get("arguments", {})
        results = item.get("results")

        if tool_name == "aggregate_data":
            deterministic_count += 1

            aggregation_response = generate_aggregate_response(
                arguments,
                results,
                question
            )

            aggregation_summaries.append(
                aggregation_response["summary"]
            )

            deterministic_findings.extend(
                aggregation_response["key_findings"]
            )

            evidence.append({
                "tool": tool_name,
                "arguments": arguments,
                "python_generated_findings": aggregation_response
            })

        elif tool_name == "calculate_percentage":
            deterministic_count += 1

            percentage_response = generate_percentage_response(
                arguments,
                results,
                question
            )

            aggregation_summaries.append(
                percentage_response["summary"]
            )

            deterministic_findings.extend(
                percentage_response["key_findings"]
            )

            evidence.append({
                "tool": tool_name,
                "arguments": arguments,
                "python_generated_findings": percentage_response
            })

        elif tool_name == "visualize_data":
            evidence.append({
                "tool": tool_name,
                "chart_type": results.get("chart_type"),
                "x_column": results.get("x_column"),
                "y_column": results.get("y_column"),
                "title": results.get("title"),
                "note": "A chart was successfully generated."
            })

        else:
            evidence.append({
                "tool": tool_name,
                "arguments": arguments,
                "results": results
            })

    # If every tool performed deterministic calculation, use Python only.
    if deterministic_count == len(tool_results):
        return {
            "summary": " ".join(aggregation_summaries),
            "key_findings": deterministic_findings
        }

    # For mixed tool results, ask Qwen to explain the evidence.
    if final_message:
        evidence.append({
            "manager_analysis": final_message
        })

    try:
        if session_config is not None:
            ai_response = _generate_llm_response(
                question,
                evidence,
                session_config=session_config
            )
        else:
            ai_response = _generate_llm_response(
                question,
                evidence
            )
    except TypeError:
        ai_response = _generate_llm_response(
            question,
            evidence
        )

    # Add Python-generated aggregation findings.
    ai_response["key_findings"].extend(
        deterministic_findings
    )

    return ai_response
