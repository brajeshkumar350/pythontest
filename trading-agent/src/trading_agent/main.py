from trading_agent.graph.workflow import build_workflow


def main() -> None:
    symbol = input("NSE symbol (e.g. RELIANCE): ").strip().upper()
    if not symbol:
        raise SystemExit("A symbol is required.")
    print(build_workflow().invoke({"symbol": symbol}))


if __name__ == "__main__":
    main()
