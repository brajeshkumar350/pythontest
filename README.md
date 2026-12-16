# How to Run

From the repository root, enter the `ytscraper` directory:

```powershell
cd ytscraper
```

Copy `.env.example` to `.env` and add your API key to `.env` (a Groq or Gemini
key is required).

Then sync the dependencies, load the bundled index, and start the application:

```powershell
uv sync
uv run ytrag load
uv run ytrag serve
```

Once the server starts, open <http://127.0.0.1:8000> in your browser.