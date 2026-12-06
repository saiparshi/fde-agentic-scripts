import time
from openai import OpenAI
from google.colab import userdata

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=userdata.get("OPENROUTER_API_KEY")
)
MODEL = "nvidia/nemotron-3.5-super-vl:free"
prompt = "Write a detailed essay of approximately 200 words on AI in software engineering."

# Stream evaluation
start_time = time.perf_counter()
stream = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}], stream=True)
first_token_time = None

for chunk in stream:
    content = chunk.choices[0].delta.content
    if content and first_token_time is None:
        first_token_time = time.perf_counter()

print(f"Time to First Content: {first_token_time - start_time:.3f} seconds")
