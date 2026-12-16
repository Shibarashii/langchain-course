from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


@tool
def search(query: str) -> str:
    """
    Searches the web based on the query

    Args:
        query: The search terms to look up
    """
    print("Using `search` tool...")
    print(f"Searching for: {query}")
    return "Tokyo, Japan — current conditions (updated 10 min ago): Sunny, 18°C, humidity 45%."


llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="low")
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages":[HumanMessage(content="What is the weather in Tokyo?")]})
    print(result["messages"][-1].content[0]["text"])


if __name__ == "__main__":
    main()
