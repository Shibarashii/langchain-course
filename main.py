from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()

class Source(BaseModel):
    url: str = (Field(description="The URL of the source"))


class AgentResponse(BaseModel):
    answer: str = (Field(description="The agent's answer to the query"))
    sources: list[Source] = Field(default_factory=list, description="The list of sources used to generate the answer")

llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="low")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="Search for three entry level AI Engineer job postings in LinkedIn in the Philippines. Search in depth")]}
    )
    print(result["messages"][-1].content[0]["text"])


if __name__ == "__main__":
    main()
