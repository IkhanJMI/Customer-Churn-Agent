# Customer Churn Agent

Finds the customers of a subscription product who are most likely to cancel in the
next 30 days. It simulates a SaaS company's app data, trains a churn risk model on
it, and refreshes the data and risk scores with a nightly job. Everything runs on
your own computer, with no API key or paid service.

## Architecture

```mermaid
flowchart LR
    A[Customer simulator] -->|logins, usage, payments, tickets| B[(app.db)]
    A -->|hidden churn reasons| C[(truth.db)]
    B --> D[Feature builder]
    D --> E[Risk model]
    E -->|daily risk scores| B
    F[Nightly job] --> A
    F --> E
```

| Part | File | What it does |
|---|---|---|
| Simulator | `churn_agent/simulator.py` | Creates customers and their activity, one day at a time |
| Database | `churn_agent/db.py` | SQLite storage |
| Features | `churn_agent/features.py` | Turns raw activity into one row per customer |
| Model | `churn_agent/modeling.py`, `risk.py` | Compares models, keeps the better one, scores customers |
| Real-data test | `churn_agent/retail.py` | Tests the approach on UCI Online Retail II |
| Nightly job | `run_nightly.py` | Adds missing days, then updates the scores |

## Basics

- **Simulated customers.** Some develop a hidden problem, such as product errors,
  failed payments or a competitor evaluation, and show noisy signs of it before
  leaving or recovering.
- **Hidden answers stay separate.** The real churn reasons are in `truth.db`, which
  the model never reads.
- **No data leakage.** Features use only records from before the prediction date, and
  training outcomes finish before the test period starts.
- **Tested on real data.** On about 1 million real shop transactions, the approach
  reached an AUC of 0.763, against 0.656 for a simple "longest since last order" rule.
  Churn there means no purchase in the next 90 days. Scores on the simulated customers
  only show that the code works.

## Steps to run

You need Git and Python 3.12 or newer.

**Windows (PowerShell)**

```powershell
git clone https://github.com/IkhanJMI/Customer-Churn-Agent.git
cd Customer-Churn-Agent
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m churn_agent init
.venv\Scripts\python -m churn_agent train
```

**macOS / Linux**

```bash
git clone https://github.com/IkhanJMI/Customer-Churn-Agent.git
cd Customer-Churn-Agent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m churn_agent init
.venv/bin/python -m churn_agent train
```

If creating the environment fails on Windows, move the folder somewhere with a
short path, such as `C:\projects`.

### Commands

Run these with the Python inside `.venv`, as above.

| Command | What it does |
|---|---|
| `python -m churn_agent init` | Creates 500 customers with a year of history |
| `python -m churn_agent train` | Trains the risk model and shows the riskiest customers |
| `python -m churn_agent status` | Summarises the data |
| `python run_nightly.py` | Adds missing days and updates the scores; safe to repeat |
| `python -m churn_agent evaluate-real` | Downloads the UCI data (46 MB) and repeats the real-data test |
| `python -m pytest` | Runs the tests |

## Data credit

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is downloaded and
cleaned by the code, not included in this repo.
