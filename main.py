from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()


llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="low")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="Search for entry level AI Engineer jobs in LinkedIn in the Philippines")]}
    )
    print(result["messages"][-1].content[0]["text"])


if __name__ == "__main__":
    main()
