import os
from openai import OpenAI
from pydantic import BaseModel
from google.colab import userdata

# Initialize Client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=userdata.get("OPENROUTER_API_KEY")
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
