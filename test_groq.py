import os
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": (
                "Evaluate this statement: "
                "'Water freezes at 0 degrees Celsius.' "
                "Return JSON with supported=true or false."
            )
        }
    ],
    temperature=0,
    max_completion_tokens=200
)

print(response.choices[0].message.content)
print("Model:", response.model)