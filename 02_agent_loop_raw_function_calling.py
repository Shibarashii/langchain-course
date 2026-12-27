import json

from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI
from openai.types.responses import ResponseInputParam, ToolParam

load_dotenv()

MAX_ITERATIONS = 10
PROVIDER = "openai"
# MODEL = "qwen3.5:9b"
MODEL = "gpt-6-luna"


client = wrap_openai(OpenAI())


# --- Tools ---

@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Availabale tiers: bronze, silver, gold."""
    print(
        f"    >> Executing apply_discount(price={price}), discount_tier='{discount_tier}' "
    )
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


tools_for_llm: list[ToolParam] = [
    {
        "type": "function",
        "name": "get_product_price",
        "description": "Look up the price of a product in the catalog.",
        "parameters": {
            "type": "object",
            "properties": {
                "product": {
                    "type": "string",
                    "description": "The name of the product.",
                }
            },
            "required": ["product"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "apply_discount",
        "description": "Apply a discount tier to a price and return the final price. Availabale tiers: bronze, silver, gold.",
        "parameters": {
            "type": "object",
            "properties": {
                "price": {
                    "type": "number",
                    "description": "The price of the product",
                },
                "discount_tier": {
                    "type": "string",
                    "description": "The discount tier applied ('bronze', 'silver', or 'gold')",
                },
            },
            "required": ["price", "discount_tier"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


# --- Agent Loop ---
@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }

    print(f"Question: {question}")
    print("=" * 60)
    messages: ResponseInputParam = [
        {
            "role": "system",
            "content": (
                "You are a helpful shopping assistant. You have access to a product catalog tool and a discount tool. \n\n"
                "STRICT RULES - you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price - do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. Always use the apply_discount. \n"
                "4. If the user does not specify a discount tier, ask them which tier to use - do NOT assume one."
            ),
        },
        {
            "role": "user",
            "content": question,
        },
    ]
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = client.responses.create(
            model=MODEL, tools=tools_for_llm, input=messages
        )
        messages += ai_message.output  # type: ignore

        has_tool_call = False

        for item in ai_message.output:
            if item.type == "function_call":
                has_tool_call = True
                tool_name = item.name
                tool_args = json.loads(item.arguments)
                tool_id = item.call_id

                print(f"    [Tool Call] {tool_name} with args: {tool_args}")
                tool_to_use = tools_dict[tool_name]
                observation = tool_to_use(**tool_args)

                print(f"    [Tool Result] {observation}")
                messages.append(
                    {
                        "type": "function_call_output",
                        "call_id": tool_id,
                        "output": str(observation),
                    }
                )

        if not has_tool_call:
            return ai_message.output_text


    print("ERROR: Max iterations reached without a final answer")


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    print(result)
