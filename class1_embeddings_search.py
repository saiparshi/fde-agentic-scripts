# Class 1: Embeddings & Similarity Search (2026-12-05)
# Runs locally in VS Code using environment variables

import os
from dotenv import load_dotenv
load_dotenv()
import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

def get_embeddings(texts, api_key):
    client = OpenAI(
        base_url='https://openrouter.ai/api/v1',
        api_key=api_key
    )
    response = client.embeddings.create(
        model='nvidia/nemotron-3.5-embed-8b:free',
        input=texts
    )
    sorted_data = sorted(response.data, key=lambda x: x.index)
    return np.array([item.embedding for item in sorted_data])

if __name__ == '__main__':
    api_key = os.getenv('OPENROUTER_API_KEY', 'your_api_key_here')
    
    knowledge_base = [
        'Artificial Intelligence enables machines to perform tasks that require human intelligence.',
        'Machine Learning is a subset of AI that allows systems to learn patterns from data.',
        'Generative AI creates new content such as text, images, audio and code.',
        'Embeddings convert text into numerical vectors that capture semantic meaning.',
        'Cosine Similarity measures the similarity between two vectors by calculating the cosine of their angle.'
    ]
    
    print('Generating Knowledge Base Embeddings...')
    kb_embeddings = get_embeddings(knowledge_base, api_key)
    
    query = 'Tell me about Generative AI'
    print(f'User Query: {query}')
    query_embedding = get_embeddings([query], api_key)
    
    similarity_scores = cosine_similarity(query_embedding, kb_embeddings)[0]
    best_match_idx = np.argsort(similarity_scores)[::-1][0]
    
    print('\n========== SEARCH RESULTS ==========')
    print(f'Best Match: {knowledge_base[best_match_idx]}')
    print(f'Similarity Score: {similarity_scores[best_match_idx]:.4f}')