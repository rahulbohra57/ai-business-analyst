# AI Autonomous Business Analyst

Upload a CSV or Excel file, ask a question in plain English, and get calculated results, interactive charts, business insights and a PDF report. Five specialised agents work together through LangGraph.

**Live app:** [business-analyst-a-i.streamlit.app](https://business-analyst-a-i.streamlit.app/)

![AI Analyst tab answering a question with a chart](docs/screenshots/ai-analyst.png)

## Features

- Reads CSV and Excel files and profiles them: types, missing values, duplicates and statistics
- Answers questions in plain English, with every number calculated by Pandas rather than by the AI
- Draws interactive Plotly charts when they help
- Lists findings, trends, anomalies, possible problems and recommendations with their evidence
- Creates a PDF report
- Shows how each answer was produced, agent by agent
- Runs on Groq's free plan, HuggingFace or OpenAI

## Tech stack

| Layer | Technology |
|---|---|
| Interface | Streamlit |
| Agent workflow | LangGraph, LangChain |
| AI models | Groq, HuggingFace Inference Providers, OpenAI |
| Data | Pandas, NumPy, openpyxl |
| Charts | Plotly, Kaleido |
| PDF | fpdf2 |
| Tests | pytest |

## Screenshots

All screenshots use the included synthetic sales data.

**Overview:** dataset profile and preview

![Overview tab with the sample dataset](docs/screenshots/overview.png)

**Visualizations:** interactive charts for each analysis

![Visualizations tab with a bar chart of the top 10 products](docs/screenshots/visualizations.png)

**Business Insights:** findings, problems and recommendations

![Business Insights tab with findings and recommendations](docs/screenshots/business-insights.png)

**PDF report**

![Three pages of a generated PDF report](docs/screenshots/pdf-report.png)

## What makes it agentic

Each agent has one job, its own tools or checks, and passes structured results to the next one through shared state. The query agent chooses its own data operations, sees when one is rejected and corrects it.

```
Question
   |
Data Analyst Agent ------ cannot be answered ------+
   |                                               |
Data Query Agent -------- no valid calculation ----+
   |                                               |
Visualization Agent                                |
   |                                               |
Business Insights Agent                            |
   |                                               |
Final response <-----------------------------------+
   |
Report Generator Agent   (only when a report is requested)
```

| Agent | Responsibility | Built-in safeguard |
|---|---|---|
| Data Analyst | Understands the question, picks columns, writes the plan | Removes columns that do not exist; says so when the data is insufficient |
| Data Query | Turns the plan into approved Pandas operations and runs them | Validates every argument; one round of corrections |
| Visualization | Decides whether charts help and which type fits | Refuses or replaces misleading charts |
| Business Insights | Explains results, finds trends, anomalies and problems, recommends actions | Compares every figure with the calculated results |
| Report Generator | Writes an executive summary and builds the PDF | Same figure check; still works without charts |

If an agent fails, the workflow either continues without it (charts, report) or ends with a clear message.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/rahulbohra57/ai-business-analyst.git
cd ai-business-analyst
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Charts inside the PDF need Google Chrome. If you do not have it, run `plotly_get_chrome`. Without Chrome, reports are created without charts.

## API configuration

```bash
cp .env.example .env
```

Add one key to `.env`, then restart the app:

| Provider | Variable | Default model | Where to get a key |
|---|---|---|---|
| Groq (free plan) | `GROQ_API_KEY` | `openai/gpt-oss-120b` | [API keys](https://console.groq.com/keys), no payment card needed |
| HuggingFace | `HF_TOKEN` | `openai/gpt-oss-120b` | [Token settings](https://huggingface.co/settings/tokens), with the "Inference Providers" permission |
| OpenAI | `OPENAI_API_KEY` | `gpt-6-luna` | [API keys](https://platform.openai.com/api-keys) |

`LLM_PROVIDER` sets the default provider, and the sidebar can switch it. Use `GROQ_MODEL`, `HF_MODEL` or `OPENAI_MODEL` to choose another model; it must support tool calling. The Overview tab works without any key.

Groq's free plan limits requests per day and tokens per minute ([current limits](https://console.groq.com/docs/rate-limits)). When the per-minute limit is reached, the app waits and retries, so some answers take longer.

## Run the application

```bash
streamlit run app.py
```

Then upload a file or switch on **Use the sample sales data**.

## Deploy on Streamlit Community Cloud

1. Fork this repository and sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Create an app from the fork with branch `main` and main file `app.py`.
3. Under **Advanced settings**, add your key to **Secrets**:

   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "your-key"
   ```

`packages.txt` installs Chromium, which the PDF charts need. Everyone who uses a public app shares the limits of your key.

## Example questions

- What are the top 10 products by revenue?
- Which month generated the highest revenue?
- What is the average order value?
- Which customer segments perform best?
- Which products have declining sales?
- Are there any unusual patterns in the dataset?
- Calculate month-over-month revenue growth.
- Identify correlations between numerical variables.
- What are the major business problems in this dataset?
- Give me five actionable recommendations to improve revenue.
- Create a report on regional performance.

## Accuracy and safety

- **No generated code.** The AI can only choose from nine operations in `utils/data_tools.py`: aggregate, ratio, growth, trend comparison, correlation, outliers, summary statistics, data quality and record listing. There is no `eval()` or `exec()`.
- **Numbers come from Pandas.** Statements with a figure that is not in the results are removed, and the execution log lists them.
- **Honest charts.** Pie charts need a few positive parts that form a complete total, bars start at zero, and shortened data is labelled.
- **Visible caveats.** Missing values, incomplete periods, zero denominators and shortened tables are noted next to the results.
- **Privacy.** The AI provider receives column names, example values and calculated results, including up to 50 individual records when a question needs them. The file itself is not sent. Do not upload personal or confidential data unless your provider agreement allows it.

Known limits: the figure check confirms that a number exists in the results, not that the sentence around it is right, so review the text before acting on it. There is no forecasting. Conversations last until the browser session ends. PDF text covers Latin, Greek and Cyrillic scripts, but not Chinese, Japanese, Korean or Indian scripts.

## Project structure

```
app.py                 Streamlit interface
agents/                one file per agent
workflow/state.py      shared state
workflow/graph.py      LangGraph workflow and error handling
utils/data_loader.py   CSV and Excel reading, type detection
utils/data_profiler.py dataset profile
utils/data_tools.py    the approved data operations
utils/llm_config.py    providers, models, keys and error messages
utils/pdf_generator.py PDF layout
utils/fonts/           DejaVu Sans, for currency signs and accents in the PDF
sample_data/           synthetic sales data and the script that creates it
tests/                 automated tests
packages.txt           system packages for Streamlit Community Cloud
```

## Tests

```bash
pip install pytest
pytest
```

The tests compare every calculation with independent Pandas code and cover the workflow, charts, PDF, error messages and interface. They use a scripted model, so they need no API key and do not measure the quality of a real model's answers.

## Future improvements

- Save conversations in SQLite
- Forecasting with clearly stated uncertainty
- Joining several datasets
- Direct database connections through read-only SQL
- A test set that scores answers from different models
