# 🤖 AI Data Analyst Agent

An AI-powered data analyst chatbot with **conversation memory** — upload any CSV and have a multi-turn dialogue with your data.

---

## 🚀 Quick Start

### 1. Clone / unzip the project
```bash
cd ai-analyst-agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your OpenAI API key
```bash
# Mac/Linux
export OPENAI_API_KEY="sk-your-key-here"

# Windows (Command Prompt)
set OPENAI_API_KEY=sk-your-key-here
```

> Get a free key at: https://platform.openai.com/api-keys

### 4. Run the app
```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
ai-analyst-agent/
├── app.py              # Streamlit UI with chat interface
├── agent.py            # LangChain agent + memory management
├── tools.py            # Custom data analysis tools
├── requirements.txt    # Dependencies
└── README.md
```

---

## 🧠 Features

- 📂 **CSV Upload** — drag and drop any dataset
- 💬 **Chat Memory** — agent remembers previous questions in the session
- 🔍 **EDA Tool** — auto stats, nulls, data types
- 📊 **Correlation Analysis** — highlights strong variable relationships
- 🚨 **Outlier Detection** — IQR-based flagging
- 🏷️ **Top Values** — categorical column distributions
- 💡 **Suggestion Chips** — starter questions for quick exploration

---

## 🎯 Example Questions to Try

- "Summarize this dataset"
- "Which columns have missing values?"
- "What are the strongest correlations?"
- "Are there any outliers in the sales column?"
- "What is the most common category?"
- "Based on your earlier analysis, which column is most important?"  ← memory at work!

---

## 🔧 Customization Tips

| What to change | Where |
|---|---|
| Add more tools | `tools.py` — add new `@tool` functions |
| Change LLM model | `agent.py` — update `model="gpt-4"` |
| Adjust memory length | `agent.py` — use `ConversationBufferWindowMemory(k=5)` |
| Change UI colors | `app.py` — update CSS variables |

---

## 📦 Free Datasets to Test With

- [Superstore Sales](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)
- [IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- [Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)
