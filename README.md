# Fake job ad detector

Open **Start Demo.cmd** on Windows with Python 3.13 installed. The first launch installs the Python dependencies, then Streamlit opens at `http://127.0.0.1:8501`. Keep the launcher window open while you use the app.

To run it from a terminal, open this folder in PowerShell and use these commands.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Present the demo

1. In **Live detector**, load **Suspicious offer** and select **Analyze posting**. Point out the ensemble score, cutoff, and two model scores.
2. Load **Typical listing** and analyze it for comparison. The examples are fictional. Use **Clear** to try a posting of your own.
3. Open **Model evaluation** to compare the fivefold results and see how many ads the ensemble flagged or missed. **Demo model and evaluation setup** includes the single-split test results for the saved models used in the live demo.

The saved weights and evaluation CSVs are included. Inference runs on CPU and loads the models from disk on the first analysis. The original notebook scored DistilBERT on a GPU using mixed precision, so the live scores can differ slightly from the saved test scores. The initial dependency install requires internet access. After installation, the demo can run offline.

The fraud score reflects patterns in the EMSCAD training data. Professional-looking scams can score below the cutoff, and legitimate postings with sparse details can be flagged.
