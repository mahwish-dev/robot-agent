# The robot agent from agent.py, but the model runs on Groq instead of Ollama.
#   pip install openai
#   export GROQ_API_KEY="your-key"
#   python agent_groq.py
import inspect
import json
import os

from openai import OpenAI

import robot
from agent import MAX_STEPS, SYSTEM_PROMPT, TOOLS

MODEL = "openai/gpt-oss-120b"

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"], max_retries=5)


# ----- Groq needs each tool described as JSON, so build that from the functions in agent.py -----

def describe(name, function):
    params = list(inspect.signature(function).parameters)
    parameters = {"type": "object", "properties": {p: {"type": "number"} for p in params}}
    if params:
        parameters["required"] = params
    return {"type": "function", "function": {"name": name, "description": function.__doc__, "parameters": parameters}}


SCHEMAS = [describe(name, function) for name, function in TOOLS.items()]


# ----- The loop -----

def run(task):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step}: asking the model ---")
        response = robot.wait_for(
            client.chat.completions.create, model=MODEL, messages=messages, tools=SCHEMAS
        )
        message = response.choices[0].message

        # No tool requested -> the model is finished talking
        if not message.tool_calls:
            print("\nRobot says:", message.content)
            return

        # The model asked to use one or more tools
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [call.model_dump() for call in message.tool_calls],
        })

        for call in message.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            print(f"Model wants to use: {name}({args})")

            if name in TOOLS:
                try:
                    result = TOOLS[name](**args)
                except Exception as error:
                    result = f"ERROR: {error}"
            else:
                result = f"ERROR: there is no tool called {name}"
            print("   result:", result)

            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})

    print("\nStopped: reached the step limit.")
    robot.stop()


if __name__ == "__main__":
    try:
        while True:
            task = robot.wait_for(input, "Type a task for the robot (or q to quit): ")
            if task.strip().lower() == "q":
                break
            if task.strip():
                run(task)
                print("Position:", robot.position())
    finally:
        robot.stop()