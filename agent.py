from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from tools import run_eda, get_column_info, generate_correlation, get_top_values, detect_outliers
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

SYSTEM_PROMPT = (
    "You are an expert data analyst AI assistant. "
    "When given a CSV file path, use your tools to analyze the data and answer questions accurately. "
    "Always be concise, insightful, and explain findings in plain English. "
    "If the user asks follow-up questions, refer to previous analysis in the conversation. "
    "Format numbers clearly. Use bullet points for lists of insights."
)


def create_agent():
    """Initialize Groq LLM with tools bound."""
    api_key = os.environ.get("GROQ_API_KEY")
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=str(api_key).strip()
    )
    tools = [
        run_eda,
        get_column_info,
        generate_correlation,
        get_top_values,
        detect_outliers,
    ]
    return llm.bind_tools(tools), tools


def ask_agent_with_memory(agent_tuple, filepath: str, question: str, chat_history: list) -> str:
    """Ask the agent a question with full conversation history."""
    llm_with_tools, tools = agent_tuple
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for human_msg, ai_msg in chat_history:
        messages.append(HumanMessage(content=human_msg))
        messages.append(AIMessage(content=ai_msg))
    user_prompt = f"The dataset CSV file is located at: {filepath}\n\nUser question: {question}"
    messages.append(HumanMessage(content=user_prompt))
    tool_map = {t.name: t for t in tools}
    try:
        for _ in range(5):
            response = llm_with_tools.invoke(messages)
            messages.append(response)
            if not response.tool_calls:
                return response.content
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]
                if tool_name in tool_map:
                    try:
                        result = tool_map[tool_name].invoke(tool_args)
                    except Exception as e:
                        result = f"Tool error: {str(e)}"
                else:
                    result = f"Tool '{tool_name}' not found."
                messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))
        return "I was unable to complete the analysis. Please try again."
    except Exception as e:
        return f"⚠️ Error: {str(e)}. Please try again."