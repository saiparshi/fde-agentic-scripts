# FDE Agentic Course - Python Scripts
This repository contains python scripts from the FDE Agentic course, ready to run locally in VS Code.

## How to Run These Scripts Locally

### 1. Clone the Repository
Open your local terminal and run:
```bash
git clone https://github.com/saiparshi/fde-agentic-scripts.git
cd fde-agentic-scripts
```

### 2. Set Up Virtual Environment
It is highly recommended to use a virtual environment:
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Requirements
Install all packages listed in `requirements.txt` (including python-dotenv to automatically load environment variables):
```bash
pip install -r requirements.txt
```

### 4. Configure Your OpenRouter API Key
Instead of exposing secrets in your environment, use a `.env` file:
1. Copy the template file:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` in VS Code and insert your API key:
   ```env
   OPENROUTER_API_KEY=your_actual_key_here
   ```
*(Note: `.env` is secure and added to `.gitignore` so it will never be pushed to GitHub.)*

### 5. Run Your Scripts
```bash
python class1_banking_parser.py
# OR
python class1_embeddings_search.py
```
