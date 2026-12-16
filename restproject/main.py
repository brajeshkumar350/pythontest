import argparse
import json
import os
import random
import re
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None


DEFAULT_MENU = {
    "pizza": 10,
    "burger": 8,
    "pasta": 12,
    "fries": 20,
}


class RestaurantState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    dish: str
    required_quantity: int
    available_quantity: int
    status: Literal[
        "pending",
        "unrelated",
        "confirmed",
        "partial",
        "not_available",
        "retry_order",
        "order_exhausted",
        "cooking",
        "ready",
        "cooking_failed",
        "serving",
        "complete",
        "failed",
    ]
    order_retry_attempts: int
    cook_retry_attempts: int
    serve_retry_attempts: int
    final_result: Literal["completed", "failed", "pending"]
    partial_choice: Literal["accept", "reject", ""] 
    menu: dict[str, int]
    cook_results: list[str]
    serve_results: list[str]
    cook_result_index: int
    serve_result_index: int
    seed: int


def _initial_state(args: argparse.Namespace) -> RestaurantState:
    return {
        "messages": [],
        "dish": "",
        "required_quantity": 0,
        "available_quantity": 0,
        "status": "pending",
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "serve_retry_attempts": 2,
        "final_result": "pending",
        "partial_choice": "",
        "menu": args.menu,
        "cook_results": args.cook_results,
        "serve_results": args.serve_results,
        "cook_result_index": 0,
        "serve_result_index": 0,
        "seed": args.seed,
    }


def parse_menu(value: str) -> dict[str, int]:
    if not value:
        return DEFAULT_MENU.copy()
    if value.strip().startswith("{"):
        parsed = json.loads(value)
        return {str(name).strip().lower(): int(quantity) for name, quantity in parsed.items()}

    menu: dict[str, int] = {}
    for item in value.split(","):
        name, quantity = item.rsplit("=", 1)
        menu[name.strip().lower()] = int(quantity.strip())
    return menu


def parse_result_sequence(value: str) -> list[str]:
    if not value:
        return []
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def extract_order(state: RestaurantState) -> dict:
    messages = state.get("messages", [])
    user_text = ""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            user_text = message.content
            break

    result = _extract_with_groq(user_text)
    if result is None:
        result = _extract_heuristically(user_text)

    if not result["is_food_order"]:
        print("I am a restaurant ordering assistant, so I can only help with menu orders.")
        return {
            "dish": "",
            "required_quantity": 0,
            "available_quantity": 0,
            "status": "unrelated",
        }

    dish = result["dish"].strip().lower()
    quantity = max(1, int(result["quantity"]))
    print(f"Parsed order: {quantity} x {dish}")
    return {
        "dish": dish,
        "required_quantity": quantity,
        "status": "pending",
    }


def _extract_with_groq(user_text: str) -> dict | None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or ChatGroq is None:
        return None

    try:
        llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            temperature=0,
            api_key=api_key,
        )
        prompt = (
            "Extract a restaurant order from the user text. "
            "Return only valid JSON with keys is_food_order, dish, quantity. "
            "dish must be a short dish name or an empty string. "
            "quantity must be an integer. "
            "If the text is unrelated to placing a food order, is_food_order=false "
            "and dish and quantity should be empty/0.\n\n"
            f"User: {user_text}"
        )
        response = llm.invoke(prompt)
        parsed = json.loads(str(response.content).strip())
        return {
            "is_food_order": bool(parsed.get("is_food_order")),
            "dish": str(parsed.get("dish") or ""),
            "quantity": int(parsed.get("quantity") or 0),
        }
    except Exception as exc:
        print(f"Groq extraction unavailable ({exc.__class__.__name__}); using local extraction.")
        return None


def _extract_heuristically(user_text: str) -> dict:
    text = user_text.lower().strip()
    quantity_match = re.search(r"\b(\d+)\b", text)
    quantity = int(quantity_match.group(1)) if quantity_match else 1

    food_words = [
        "pizza",
        "burger",
        "pasta",
        "fries",
        "sandwich",
        "salad",
        "soup",
        "rice",
        "curry",
    ]
    dish = next(
        (
            word
            for word in food_words
            if re.search(rf"\b{re.escape(word)}(?:s)?\b", text)
        ),
        "",
    )

    if not dish:
        for pattern in (
            r"\b(?:order|give|want|get|bring|can i have|i(?:'d| would) like)\s+(?:an?\s+|some\s+)?([a-z][a-z ]*?)"
            r"(?:\s+(?:please|now))?$",
            r"\b(?:order|want|get|bring)\s+(?:an?\s+|some\s+)?(.+)$",
        ):
            match = re.search(pattern, text)
            if match:
                candidate = re.sub(r"\b(?:please|now)\b", "", match.group(1)).strip()
                candidate = re.sub(r"\s+\d+(?:\s+|$).*$", "", candidate).strip()
                candidate = re.sub(r"^\d+\s*(?:x\s*)?", "", candidate).strip()
                if candidate:
                    dish = candidate
                    break

    is_food_order = bool(dish)
    if dish:
        quantity_match = re.search(
            rf"\b(\d+)\s*(?:x\s*)?(?:of\s*)?(?:{re.escape(dish)}|{re.escape(dish)}s?\b)",
            text,
        )
        if quantity_match:
            quantity = int(quantity_match.group(1))
        else:
            quantity_match = re.search(rf"\b(?:of\s+)?(\d+)\b", text)
            quantity = int(quantity_match.group(1)) if quantity_match else quantity

    return {"is_food_order": is_food_order, "dish": dish, "quantity": quantity}


def order_confirm(state: RestaurantState) -> dict:
    dish = state.get("dish", "")
    required = state.get("required_quantity", 0)
    menu = state.get("menu", DEFAULT_MENU)
    available = int(menu.get(dish, 0))

    if available >= required and required > 0:
        status = "confirmed"
        print(f"Order confirmed: {required} x {dish}.")
    elif available > 0:
        status = "partial"
        print(f"Only {available} x {dish} is available; you requested {required}.")
    else:
        status = "not_available"
        print(f"{dish or 'That dish'} is not available.")

    return {"available_quantity": available, "status": status}


def route_after_confirmation(state: RestaurantState) -> str:
    status = state.get("status")
    if status == "confirmed":
        return "cook"
    if status in {"partial", "not_available"}:
        return "order_decision"
    return "end"


def route_after_extraction(state: RestaurantState) -> str:
    if state.get("status") == "unrelated":
        return "end"
    return "order_confirm"


def order_decision(state: RestaurantState) -> dict:
    if state.get("status") == "partial":
        available = state.get("available_quantity", 0)
        choice = state.get("partial_choice", "")
        if not choice:
            choice = input(
                f"Accept the partial order of {available} items, or place a new order? "
                "(accept/reject): "
            ).strip().lower()
        else:
            choice = "accept" if choice == "accept" else "reject"
        if choice in {"accept", "yes", "y"}:
            dish = state.get("dish", "")
            print(f"Proceeding with partial order: {available} x {dish}.")
            return {
                "required_quantity": available,
                "status": "confirmed",
                "partial_choice": "accept",
            }
    else:
        choice = state.get("partial_choice", "")
        if not choice:
            choice = input("This dish is unavailable. Place a new order or stop? (order/stop): ").strip().lower()

    remaining = state.get("order_retry_attempts", 3)
    if remaining > 0:
        remaining -= 1
        print(f"Order retry accepted. Attempts remaining: {remaining}.")
        return {
            "status": "retry_order",
            "order_retry_attempts": remaining,
            "partial_choice": "reject",
        }

    print("Order retry attempts are exhausted.")
    return {
        "status": "order_exhausted",
        "final_result": "failed",
        "partial_choice": "reject",
    }


def route_after_order_decision(state: RestaurantState) -> str:
    if state.get("status") == "confirmed":
        return "cook"
    if state.get("status") in {"retry_order", "order_exhausted"}:
        return "end"
    return "end"


def _next_outcome(
    state: RestaurantState,
    kind: Literal["cook", "serve"],
    rng: random.Random,
) -> tuple[Literal["success", "fail"], int]:
    result_index_key = f"{kind}_result_index"
    results_key = f"{kind}_results"
    results = state.get(results_key, [])
    index = int(state.get(result_index_key, 0))

    if index < len(results):
        outcome = results[index]
        next_index = index + 1
        if outcome not in {"success", "fail"}:
            raise ValueError(f"{kind} result must be 'success' or 'fail', got: {outcome}")
        return outcome, next_index

    seed = int(state.get("seed", 0))
    rng.seed(seed + index)
    threshold = 0.60 if kind == "cook" else 0.50
    return ("success" if rng.random() < threshold else "fail"), index + 1


def cook_node(state: RestaurantState) -> dict:
    from_serve = state.get("status") == "serving"
    rng = random.Random(int(state.get("seed", 0)))
    cook_index = int(state.get("cook_result_index", 0))

    retry_attempts = int(state.get("cook_retry_attempts", 2))
    if from_serve:
        if retry_attempts <= 0:
            print("Cook retry attempts exhausted.")
            return {"status": "cooking_failed", "final_result": "failed"}
        retry_attempts -= 1
        print(f"Retrying cook after serve failure. Cook retries remaining: {retry_attempts}.")
        outcome, cook_index = _next_outcome(state, "cook", rng)
        if outcome == "success":
            print("Cooking succeeded on serve recovery.")
            return {
                "cook_retry_attempts": retry_attempts,
                "cook_result_index": cook_index,
                "status": "ready",
            }
        print("Cooking failed during serve recovery.")
        return {
            "cook_retry_attempts": retry_attempts,
            "cook_result_index": cook_index,
            "status": "cooking_failed",
            "final_result": "failed",
        }

    outcome, cook_index = _next_outcome(state, "cook", rng)
    if outcome == "success":
        print("Cooking succeeded.")
        return {
            "cook_retry_attempts": retry_attempts,
            "cook_result_index": cook_index,
            "status": "ready",
        }

    print("Cooking failed.")
    while retry_attempts > 0:
        retry_attempts -= 1
        print(f"Retrying cook. Cook retries remaining: {retry_attempts}.")
        outcome, cook_index = _next_outcome(
            {**state, "cook_result_index": cook_index},
            "cook",
            rng,
        )
        if outcome == "success":
            print("Cooking succeeded on retry.")
            return {
                "cook_retry_attempts": retry_attempts,
                "cook_result_index": cook_index,
                "status": "ready",
            }

    print("Cooking failed and retries are exhausted.")
    return {
        "cook_retry_attempts": 0,
        "cook_result_index": cook_index,
        "status": "cooking_failed",
        "final_result": "failed",
    }


def route_after_cook(state: RestaurantState) -> str:
    if state.get("status") == "ready":
        return "serve"
    return "end"


def serve_node(state: RestaurantState) -> dict:
    rng = random.Random(int(state.get("seed", 0)))
    serve_attempts = int(state.get("serve_retry_attempts", 2))
    serve_index = int(state.get("serve_result_index", 0))

    outcome, serve_index = _next_outcome(state, "serve", rng)
    if outcome == "success":
        print("Serving succeeded.")
        return {
            "serve_result_index": serve_index,
            "status": "complete",
            "final_result": "completed",
        }

    print("Serving failed.")
    if serve_attempts > 0:
        serve_attempts -= 1
        print(f"Serving failed; cook/serve recovery will run. Serve retries remaining: {serve_attempts}.")
        return {
            "serve_retry_attempts": serve_attempts,
            "serve_result_index": serve_index,
            "status": "serving",
        }

    print("Serving retries are exhausted.")
    return {
        "serve_retry_attempts": 0,
        "serve_result_index": serve_index,
        "status": "failed",
        "final_result": "failed",
    }


def route_after_serve(state: RestaurantState) -> str:
    status = state.get("status")
    if status == "complete":
        return "end"
    if status == "serving":
        return "cook"
    return "end"


def finish_node(state: RestaurantState) -> dict:
    status = state.get("status")
    if state.get("final_result") == "completed" or status == "complete":
        message = "Your order is complete. Thank you!"
    elif status in {"retry_order", "order_exhausted"}:
        message = "We could not place the order within the allowed retries."
    elif status == "unrelated":
        message = "Please place a restaurant order."
    else:
        message = "Sorry, we could not complete your order."
    print(message)
    return {
        "messages": [AIMessage(content=message)],
        "final_result": "completed" if status == "complete" else "failed",
    }


def build_graph():
    graph = StateGraph(RestaurantState)
    graph.add_node("extract_order", extract_order)
    graph.add_node("order_confirm", order_confirm)
    graph.add_node("order_decision", order_decision)
    graph.add_node("cook", cook_node)
    graph.add_node("serve", serve_node)
    graph.add_node("finish", finish_node)

    graph.set_entry_point("extract_order")
    graph.add_conditional_edges(
        "extract_order",
        route_after_extraction,
        {"order_confirm": "order_confirm", "end": "finish"},
    )
    graph.add_conditional_edges(
        "order_confirm",
        route_after_confirmation,
        {"cook": "cook", "order_decision": "order_decision", "end": "finish"},
    )
    graph.add_conditional_edges(
        "order_decision",
        route_after_order_decision,
        {"cook": "cook", "end": "finish"},
    )
    graph.add_conditional_edges("cook", route_after_cook, {"serve": "serve", "end": "finish"})
    graph.add_conditional_edges(
        "serve",
        route_after_serve,
        {"cook": "cook", "end": "finish"},
    )
    graph.add_edge("finish", END)
    return graph.compile()


def run_interactive(args: argparse.Namespace) -> None:
    app = build_graph()
    state = _initial_state(args)

    print("Restaurant Order Agent")
    print("Menu:", ", ".join(f"{dish} ({quantity})" for dish, quantity in args.menu.items()))

    while state["order_retry_attempts"] > 0:
        user_text = input("\nWhat would you like to order? ").strip()
        if not user_text:
            continue

        state = app.invoke({
            **state,
            "messages": [*state.get("messages", []), HumanMessage(content=user_text)],
        })

        if state.get("status") == "complete":
            break
        if state.get("status") in {"retry_order", "unrelated"}:
            state["partial_choice"] = ""
            continue
        if state.get("status") in {"cooking_failed", "failed", "order_exhausted"}:
            break


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LangGraph restaurant order agent")
    parser.add_argument("--menu", type=parse_menu, default=DEFAULT_MENU)
    parser.add_argument("--cook-results", type=parse_result_sequence, default=[], help="Comma-separated scripted cook outcomes")
    parser.add_argument("--serve-results", type=parse_result_sequence, default=[], help="Comma-separated scripted serve outcomes")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_interactive(args)


if __name__ == "__main__":
    main()
