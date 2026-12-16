# Restaurant Order Agent

An interactive LangGraph restaurant ordering assistant.

## Run

```powershell
uv sync
uv run python main.py
```

Set `GROQ_API_KEY` and optionally `GROQ_MODEL` to use Groq for order extraction.
Without Groq credentials, the app uses local heuristic extraction.

## Menu

The default menu is pizza (10), burger (8), pasta (12), and fries (20).
Override it with JSON or comma-separated values:

```powershell
uv run python main.py --menu '{"pizza":10,"burger":8}'
uv run python main.py --menu "pizza=10,burger=8,pasta=12"
```

## Deterministic tests

Script cook and serve outcomes in call order:

```powershell
uv run python main.py --cook-results "fail,success" --serve-results "fail,success"
```