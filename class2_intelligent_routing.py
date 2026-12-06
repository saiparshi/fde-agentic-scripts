from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Literal
from google.colab import userdata

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=userdata.get("OPENROUTER_API_KEY")
)

class ModelRouting(BaseModel):
    complexity: Literal["simple", "complex"]
    selected_model: Literal["openai/gpt-4o-mini", "openai/gpt-6-luna"]
    reason: str = Field(description="Explain why this model was selected")
