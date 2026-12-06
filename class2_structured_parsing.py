import os
from openai import OpenAI
from pydantic import BaseModel

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Model configuration
MODEL = "nvidia/nemotron-3.5-super-vl:free"

# Read API key
api_key = os.getenv("OPENROUTER_API_KEY")

# Initialize Client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

class Ticket(BaseModel):
    category: str
    priority: int
    summary: str

class CustomerFeedback(BaseModel):
    sentiment: str
    topic: str
    summary: str
    recommended_action: str

def create_schema(pydantic_model):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": pydantic_model.__name__.lower(),
            "strict": True,
            "schema": {
                **pydantic_model.model_json_schema(),
                "additionalProperties": False
            }
        }
    }

test_cases = [

    (
        Ticket,
        "Login crashes on iOS after entering the password. "
        "Classify this support ticket."
    ),

    (
        CustomerFeedback,
        "The product is excellent, but customer support "
        "takes three days to respond. Analyze this feedback."
    )
]

if __name__ == "__main__":
    for pydantic_model, question in test_cases:

        print("\n====================================")
        print("MODEL:", MODEL)
        print("PYDANTIC CLASS:", pydantic_model.__name__)
        print("====================================")

        schema = create_schema(pydantic_model)

        try:

            response = client.chat.completions.create(

                model=MODEL,

                response_format=schema,

                messages=[
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            )

            result = pydantic_model.model_validate_json(
                response.choices[0].message.content
            )

            print("\nLLM RESPONSE:")
            print(result.model_dump())

        except Exception as e:

            print("ERROR:", e)