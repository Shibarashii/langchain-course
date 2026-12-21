from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

load_dotenv()

class AgentResponse(BaseModel):
    answer: str = Field(description="The agent's answer to the query.")
    source: str = Field(description="The source of the information")


@tool
def get_weather():
    """Search the weather."""
    print("Searching the weather...")
    return "The weather is scorching hot"

llm = ChatOllama(model="qwen3.5:9b", reasoning=False, temperature=0)
tools = [get_weather]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse, system_prompt="You must give a final answer by calling the AgentResponse tool")

def main():
    result = agent.invoke({"messages":[HumanMessage(content="What is the weather today? Answer in a professional tone.")]})
    print(result["structured_response"])


if __name__ == "__main__":
    main()
