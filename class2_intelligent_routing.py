from pydantic import BaseModel, Field
from typing import Literal
from openai import OpenAI

import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError(
        "OPENROUTER_API_KEY is missing. Check your .env file."
    )

client = OpenAI(
    base_url='https://openrouter.ai/api/v1',
    api_key=api_key
)

class ModelRouting(BaseModel):

    complexity: Literal["simple", "complex"]

    selected_model: Literal[
        "openai/gpt-4o-mini",
        "openai/gpt-6-luna"
    ]

    reason: str = Field(
        description="Explain why this model was selected"
    )

routing_schema = {
    "type": "json_schema",
    "json_schema": {
        "name": "model_routing",
        "strict": True,
        "schema": {
            **ModelRouting.model_json_schema(),
            "additionalProperties": False
        }
    }
}

ROUTER_MODEL = "recursive/flint-v1.1:free"

def classify_question(question):

    router_prompt = f"""
        You are an intelligent LLM model router.

        Analyze the complexity of the user's question.

        Select:
        - simple: For basic explanations, definitions and straightforward coding.
        - complex: For advanced reasoning, architecture, debugging,
        multi-step engineering and complex coding.

        Select the corresponding execution model:
        - simple -> openai/gpt-4o-mini
        - complex -> openai/gpt-6-luna

        Question:
        {question}
        """

    response = client.chat.completions.create(
        model=ROUTER_MODEL,
        messages=[
            {"role": "user", "content": router_prompt}
        ],
        response_format=routing_schema,
        max_tokens=300
    )

    raw_output = response.choices[0].message.content

    if not raw_output:
        raise ValueError("Router returned empty content")

    # Validate the JSON using Pydantic
    routing = ModelRouting.model_validate_json(raw_output)

    print("\nRouter Decision:")
    print(routing.model_dump_json(indent=2))

    return routing

def intelligent_chat(question):

    # Step 1: Classify
    routing = classify_question(question)

    # Step 2: Select model
    selected_model = routing.selected_model

    print("\nComplexity:", routing.complexity)
    print("Selected Model:", selected_model)
    print("Reason:", routing.reason)

    # Step 3: Execute
    response = client.chat.completions.create(
        model=selected_model,
        messages=[
            {
                "role": "user",
                "content": question
            }
        ],
        max_tokens=1000
    )

    # Step 4: Display response
    print("\nGenerated Response:")
    print(response.choices[0].message.content)

    print("\nToken Usage:")
    print("Input:", response.usage.prompt_tokens)
    print("Output:", response.usage.completion_tokens)
    print("Total:", response.usage.total_tokens)

    return response

if __name__ == "__main__":

    print("================================")
    print(" Intelligent LLM Model Router")
    print("================================")

    while True:

        question = input("\nEnter your question (or type exit): ")

        if question.lower() in ["exit", "quit"]:
            print("Exiting application...")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        try:
            intelligent_chat(question)

        except Exception as e:
            print(f"\nError occurred: {e}")