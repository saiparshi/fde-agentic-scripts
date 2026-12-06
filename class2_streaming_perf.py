
import time
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Read API key
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

# Initialize OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

# Model configuration
MODEL = "nvidia/nemotron-3.5-super-vl:free"

prompt = """
Write a detailed essay of approximately 200 words
on AI in software engineering.
"""


def evaluate_streaming():

    print("\nStarting streaming performance test...")
    print("Model:", MODEL)
    print("-" * 50)

    start_time = time.perf_counter()
    first_token_time = None

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            stream=True
        )

        print("\nGenerated Response:\n")

        for chunk in stream:

            content = chunk.choices[0].delta.content

            if content:

                # Capture first content arrival
                if first_token_time is None:
                    first_token_time = time.perf_counter()

                # Display streamed content
                print(content, end="", flush=True)

        end_time = time.perf_counter()

        print("\n\n" + "-" * 50)

        # Calculate performance metrics
        if first_token_time is not None:

            ttfc = first_token_time - start_time
            total_time = end_time - start_time

            print(f"Time to First Content: {ttfc:.3f} seconds")
            print(f"Total Execution Time: {total_time:.3f} seconds")

        else:
            print("No content received from the model.")

    except Exception as e:
        print(f"\nStreaming Error: {e}")


if __name__ == "__main__":

    print("===================================")
    print(" LLM Streaming Performance Testing")
    print("===================================")

    evaluate_streaming()
