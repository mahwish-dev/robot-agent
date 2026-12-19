from ollama import chat
import robot

MODEL = "qwen3:4b"      # <-- must match the name shown by "ollama list"
MAX_STEPS = 10          # safety limit: the loop can never run forever
MIN_DISTANCE = 30       # cm, enforced in code, not just in the prompt


# ----- The tools the model is allowed to use -----
# The text in triple quotes tells the model what each tool does.

def get_distance() -> float:
    """Read the distance sensor. Returns the distance to the nearest obstacle in front of the robot, in centimetres."""
    return robot.get_distance()

def move_forward(speed: float, duration: float) -> str:
    """Move the robot forward. speed is a number from 0.1 to 1.0. duration is in seconds, from 0.1 to 2. Distance moved in centimetres = speed * duration, so speed 0.5 for 1 second moves 50 cm."""
    if not (0 < speed <= 1.0):
        return "ERROR: speed must be between 0.1 and 1.0. Nothing was done."
    if not (0 < duration <= 2.0):
        return "ERROR: duration must be between 0.1 and 2 seconds. Nothing was done."
    distance = robot.get_distance()
    travel = speed * duration * robot.SECONDS_TO_CM
    if distance - travel < MIN_DISTANCE:
        robot.stop()
        return f"BLOCKED: obstacle at {distance} cm, this move would get closer than {MIN_DISTANCE} cm. Did not move."
    robot.move_forward(speed, duration)
    return f"Moved forward {travel:.1f} cm."

def rotate(angle: float) -> str:
    """Rotate the robot. angle is in degrees, from -180 to 180. Positive turns left, negative turns right."""
    if not (1 <= abs(angle) <= 180):
        return "ERROR: angle size must be between 1 and 180. Nothing was done."
    return robot.rotate(angle)

def capture_image() -> str:
    """Look through the camera. Returns a description of what is in front of the robot."""
    return robot.capture_image()

def stop() -> str:
    """Stop the robot immediately."""
    return robot.stop()


TOOLS = {
    "get_distance": get_distance,
    "move_forward": move_forward,
    "rotate": rotate,
    "capture_image": capture_image,
    "stop": stop,
}

SYSTEM_PROMPT = (
    "You control a small simulated robot. "
    "Do exactly what the task asks and nothing more. "
    "Never move or rotate unless the task asks you to. "
    "Always check get_distance before moving. "
    "Move in short steps. If the distance is below 30 cm, call stop. "
    "When the task is finished, reply in one short sentence."
)


# ----- The loop -----

def run(task):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step}: asking the model ---")
        response = robot.wait_for(chat, MODEL, messages=messages, tools=list(TOOLS.values()), think=False)
        messages.append(response.message)

        # No tool requested -> the model is finished talking
        if not response.message.tool_calls:
            print("\nRobot says:", response.message.content)
            return

        # The model asked to use one or more tools
        for call in response.message.tool_calls:
            name = call.function.name
            args = call.function.arguments
            print(f"Model wants to use: {name}({args})")

            if name in TOOLS:
                try:
                    result = TOOLS[name](**args)
                except Exception as error:
                    result = f"ERROR: {error}"
            else:
                result = f"ERROR: there is no tool called {name}"

            messages.append({"role": "tool", "tool_name": name, "content": str(result)})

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