import os

from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

completion = client.responses.create(
    model="gpt-5.2",
    input=[
        {
            "role": "system",
            "content": [{"type": "input_text", "text": "You're a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Write a limerick about the Python programming language.",
                }
            ],
        },
    ],
)

response = completion.output_text
print(response)
