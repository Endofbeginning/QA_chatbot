# GPT-Style Question Answering System
**CS 6030 – Natural Language Processing | Prince Gurung | William Paterson University**

---

## Overview

This project implements a Question Answering (QA) system using a GPT-style Large Language Model via the OpenAI API. Given a context paragraph and a natural language question, the system returns a clear, generated answer.

---

## Requirements

- Python 3.8 or higher
- An OpenAI API key ([get one here](https://platform.openai.com))
- Internet connection

---

## Setup Instructions

### 1. Clone or download the project
```bash
git clone <your-repo-url>
cd qa_project
```

### 2. Create a virtual environment
```bash
python -m venv venv

# macOS/Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install openai python-dotenv
```

### 4. Add your API key
Create a file named `.env` in the project root:
```
OPENAI_API_KEY=your_openai_api_key_here
```
Rename .env.example to .env and add your OpenAI API key to run the application.

### 5. Run the application
```bash
python qa_app.py
```

---

## Usage

The app runs in two modes:

**Demo mode** — Automatically runs 3 example QA pairs to demonstrate the system.

**Interactive mode** — Enter your own context and question:
```
Enter your context (or press Enter to skip):
> Photosynthesis is the process by which plants convert sunlight into food...

Enter your question:
> How do plants make food?

Answer: Plants use photosynthesis to convert sunlight, water, and carbon dioxide
into glucose, which serves as their food source.
```

---

## Project Files

| File         | Description                          |
|--------------|--------------------------------------|
| `qa_app.py`  | Main Python application              |
| `.env`       | API key (you create this)            |
| `README.md`  | This file                            |

---

## Parameters (in qa_app.py)

| Parameter     | Default     | Effect                                      |
|---------------|-------------|---------------------------------------------|
| `model`       | gpt-4o-mini | GPT model used for generation               |
| `temperature` | 0.3         | Lower = more focused; higher = more varied  |
| `max_tokens`  | 300         | Max length of the generated answer          |
