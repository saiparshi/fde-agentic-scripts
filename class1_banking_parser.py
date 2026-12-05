# Class 1: Banking Extraction Parser (2026-12-05)
# Runs locally in VS Code using environment variables

import os
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI

def extract_banking_info(user_message, api_key):
    client = OpenAI(
        base_url='https://openrouter.ai/api/v1',
        api_key=api_key
    )
    
    system_prompt = '''
    You are a banking assistant. Extract:
    - customer_name
    - loan_type
    - loan_amount
    - monthly_salary
    - employment_type
    Return ONLY valid JSON. Use null for missing items.
    '''
    
    response = client.chat.completions.create(
        model='nvidia/nemotron-3.5-super-vl:free',
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_message}
        ]
    )
    return response.choices[0].message.content

if __name__ == '__main__':
    api_key = os.getenv('OPENROUTER_API_KEY', 'your_api_key_here')
    test_message = 'My name is Ahmed. I want a personal loan of 500000 rupees. My monthly salary is 80000 rupees and I am a salaried employee.'
    print('Running banking information parser locally...')
    print(extract_banking_info(test_message, api_key))