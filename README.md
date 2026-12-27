# Zippto Night Owl: is midnight delivery worth it?

Zippto, a 10-minute grocery app, launched delivery from midnight to 4 AM in 4 cities and gave a random half of its users free night delivery. This project uses 16 weeks of orders to answer two questions: do night orders make money, and does free delivery build a habit?

**Live dashboard:** https://zippto-night-owl-panademic.streamlit.app

**Report:** [report.pdf](report.pdf) (the CFO memo is on page 8)

## Main findings

- **Night orders lose money.** Each one loses ₹21.52 after store cost, while a day order makes ₹97.17.
- **The cause is low volume.** A store needs about 47 orders a night to cover its cost and gets 33.
- **Free delivery fades.** It raised night orders by 14.9% overall (95% interval 10.0% to 19.7%), but the weekly lift fell from 37% to about 0% in eight weeks.

## What is in this repo

| File | What it does |
| --- | --- |
| `01_cleaning.ipynb` | Cleans the raw orders: 340,249 rows become 316,981 delivered orders |
| `02_analysis.ipynb` | Margin, the 12 business questions with SQL, the experiment, and two bonus analyses |
| `report.pdf` | The full report: M1 to M7 and the bonus analyses |
| `app.py` | Streamlit dashboard with filters and drill-down |
| `data/` | The raw dataset and its questions |
| `data_clean/` | The cleaned orders, made by the first notebook |

## Run it yourself

Install the packages and open the dashboard:

```
pip install -r requirements.txt
streamlit run app.py
```

The notebooks also need Jupyter, SciPy, statsmodels and Matplotlib:

```
pip install notebook scipy statsmodels matplotlib
```

Run `01_cleaning.ipynb` first, then `02_analysis.ipynb`.

## Use of AI

I wrote the cleaning notebook with guidance from Claude, an AI assistant. Claude wrote the code for the analysis notebook and the dashboard.
