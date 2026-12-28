import os
import pandas as pd
import pytest
import requests

from app.tools import aggregate_data


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"


df = pd.DataFrame({
    "City": ["Delhi", "Mumbai", "Delhi", "Mumbai", "Chennai"],
    "Sales": [500, 700, 300, 900, 400]
})


tools = [
    {
        "type": "function",
        "function": {
            "name": "aggregate_data",
            "description": (
                "Calculate aggregations on a dataset. "
                "Use this tool whenever the user asks for "
                "grouped calculations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string",
                        "enum": ["City"]
                    },
                    "target_column": {
                        "type": "string",
                        "enum": ["Sales"]
                    },
                    "operation": {
                        "type": "string",
                        "enum": ["mean", "sum", "min", "max", "count"]
                    }
                },
                "required": [
                    "group_column",
                    "target_column",
                    "operation"
                ]
            }
        }
    }
]


def _run_tool_call():
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an AI data analyst. "
                    "You must use the aggregate_data tool "
                    "to perform grouped calculations. "
                    "Do not explain or describe the tool. "
                    "Call the tool directly."
                )
            },
            {
                "role": "user",
                "content": (
                    "Calculate the total sales for each city. "
                    "Use the aggregate_data tool now."
                )
            }
        ],
        "tools": tools,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    message = result["message"]
    tool_calls = message.get("tool_calls", [])

    if not tool_calls:
        return None

    executed = []
    for tool_call in tool_calls:
        function_name = tool_call["function"]["name"]
        arguments = tool_call["function"]["arguments"]

        if function_name != "aggregate_data":
            raise ValueError(f"Unknown function selected: {function_name}")

        group_column = arguments["group_column"]
        target_column = arguments["target_column"]
        operation = arguments["operation"]

        if group_column not in df.columns:
            raise ValueError(f"Invalid group column: {group_column}")

        if target_column not in df.columns:
            raise ValueError(f"Invalid target column: {target_column}")

        if operation not in ["mean", "sum", "min", "max", "count"]:
            raise ValueError(f"Invalid operation: {operation}")

        result_df = aggregate_data(
            df,
            group_column=group_column,
            target_column=target_column,
            operation=operation
        )
        executed.append((function_name, arguments, result_df))

    return executed


def test_tool_call(monkeypatch):
    """Unit test verifying Ollama tool-call request format, validation, and execution without live Ollama."""
    captured = {}

    class MockOllamaResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "aggregate_data",
                                "arguments": {
                                    "group_column": "City",
                                    "target_column": "Sales",
                                    "operation": "sum"
                                }
                            }
                        }
                    ]
                }
            }

    def fake_post(url, json=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return MockOllamaResponse()

    monkeypatch.setattr("requests.post", fake_post)

    executed = _run_tool_call()

    assert captured["url"] == OLLAMA_URL
    assert captured["json"]["model"] == MODEL_NAME
    assert captured["json"]["stream"] is False
    assert captured["json"]["tools"] == tools
    assert captured["timeout"] == 120

    assert executed is not None
    assert len(executed) == 1

    function_name, arguments, result_df = executed[0]
    assert function_name == "aggregate_data"
    assert arguments == {
        "group_column": "City",
        "target_column": "Sales",
        "operation": "sum"
    }

    city_totals = dict(zip(result_df["City"], result_df["result"]))
    assert city_totals == {
        "Chennai": 400,
        "Delhi": 800,
        "Mumbai": 1600
    }


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("INSIGHTFORGE_RUN_LIVE_LLM_TESTS") != "1",
    reason="Set INSIGHTFORGE_RUN_LIVE_LLM_TESTS=1 to run live Ollama integration tests."
)
def test_tool_call_live_ollama():
    """Optional live integration test against a running local Ollama instance."""
    executed = _run_tool_call()
    assert executed is not None
    assert len(executed) >= 1
    function_name, arguments, result_df = executed[0]
    assert function_name == "aggregate_data"
    assert arguments["group_column"] == "City"
    assert arguments["target_column"] == "Sales"
    assert not result_df.empty


if __name__ == "__main__":
    results = _run_tool_call()
    if not results:
        print("\nQwen did not select a tool.")
    else:
        for fn_name, args, res_df in results:
            print("\nFunction selected:", fn_name)
            print("Arguments:", args)
            print("\nActual Python calculation:")
            print(res_df)
