# Vietnamese Text-to-SQL Lab

Compare accented and unaccented Vietnamese questions using the same schema, gold SQL and few-shot examples. The evaluation covers 165 questions from three databases. Only `college_2` supplies examples.

## Setup

Use Python 3.11 or newer and Poetry. Review the [ViText2SQL terms](https://github.com/VinAIResearch/ViText2SQL) before downloading the dataset for research or education. The repository excludes the dataset, derived samples and predictions.

```powershell
poetry install --no-root
git clone https://github.com/VinAIResearch/ViText2SQL.git
Copy-Item .env.example .env
```

Set your API key and model in `.env`. Requests send the selected schema, questions and any few-shot examples to the configured endpoint. Choose a provider permitted for your use of the dataset.

## Run

```powershell
poetry run python extract/extract_schemas.py
poetry run python extract/extract_sql.py
poetry run python -m unittest test_metrics
poetry run python evaluate.py
poetry run python -c "from evaluate import run; run(no_accent=True)"
```

Each evaluation starts two processes with eight asynchronous workers each. Results are cached locally. Repeating a run retries missing responses. Move the relevant cache directory out of `output/` to generate fresh predictions.

Open `main.ipynb` and `no_accent.ipynb` from the project root with the Poetry kernel. The first notebook runs the accented baseline. The second compares the four conditions. Set `retry_missing = True` there to generate missing unaccented predictions.

`oneshot.json` is the historical filename for the zero-example condition. `fewshot.json` uses three examples. Baseline files are under `output/` and unaccented files under `output/no_accent/`. Compare by `(db_id, index)`. The metrics compare normalized SQL structure and tokens without executing SQL.
