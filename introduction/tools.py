import json
import os

import requests
from openai import OpenAI
from pydantic import BaseModel, Field

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

"""
docs: https://platform.openai.com/docs/guides/function-calling
"""

# --------------------------------------------------------------
# Define the tool (function) that we want to call
# not connected to open ai.  this is your own function
# --------------------------------------------------------------


def get_weather(latitude, longitude):
    """This is a publically available API that returns the weather for a given location."""
    response = requests.get(
        f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,wind_speed_10m&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
    )
    data = response.json()
    return data["current"]


# --------------------------------------------------------------
# Step 1: Call model with get_weather tool defined
# --------------------------------------------------------------

tools = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get current temperature for provided coordinates in celsius.",
        "parameters": {
            "type": "object",
            "properties": {
                "latitude": {"type": "number"},
                "longitude": {"type": "number"},
            },
            "required": ["latitude", "longitude"],
        },
    },
]

system_prompt = "You are a helpful weather assistant."

input_list = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "What's the weather like in Paris today?"},
]

# 2. Prompt the model with tools defined
completion = client.responses.create(
    model="gpt-5.2",
    tools=tools,
    input=input_list,
)

#completion = client.chat.completions.create(
#    model="gpt-5.2",
#    messages=input_list,
#    tools=tools,
#)

# --------------------------------------------------------------
# Step 2: Model decides to call function(s)
# --------------------------------------------------------------
completion.model_dump()

# Step 3: Execute get_weather function
# --------------------------------------------------------------

def call_function(name, args):
    if name == "get_weather":
        return get_weather(**args)

tool_outputs = []

for item in completion.output:
    name = item.name
    args = json.loads(item.arguments)
    #input_list.append(completion.choices[0].message)

    result = call_function(name, args)
    
    tool_outputs.append(
        {
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": json.dumps(result),
        }
    )


# --------------------------------------------------------------
# Step 4: Supply result and call model again
# --------------------------------------------------------------

class WeatherResponse(BaseModel):
    temperature: float = Field(
        description="The current temperature in celsius for the given location."
    )
    response: str = Field(
        description="A natural language response to the user's question."
    )


completion_2 = client.responses.create(
    model="gpt-5.2",
    previous_response_id=completion.id,
    input=tool_outputs, 
    tools=tools,
)

# --------------------------------------------------------------
# Step 5: Check model response
# --------------------------------------------------------------

final_response = completion_2.output_text
print(final_response)
