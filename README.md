# Customer Churn Agent

An AI agent that finds subscription customers who are likely to cancel, investigates
why, and proposes one action for a person to approve. Thirty days later it checks
whether the customer stayed. It runs on your own computer with free tools.

![Customers at risk](docs/customers.png)

## Architecture

```mermaid
flowchart LR
    A[Customer simulator] -->|usage, payments, tickets| B[(app.db)]
    A -->|hidden churn reasons| C[(truth.db)]
    B --> D[Risk model]
    D -->|riskiest customers| E[Agent loop]
    B -->|6 read-only tools| E
    E -->|proposal and evidence| F[Dashboard: approve or reject]
    F --> G[Outcome check after 30 days]
    G -->|what worked before| E
    C --> H[Evaluation]
    E --> H
```

| Part | File | What it does |
|---|---|---|
| Simulator | `churn_agent/simulator.py` | Creates customers and their activity, one day at a time |
| Risk model | `features.py`, `modeling.py`, `risk.py` | Ranks customers by their chance of cancelling in 30 days |
| Agent | `agent.py`, `tools.py`, `llm.py` | Chooses tools, gathers evidence, proposes an action |
| Workflow | `workflow.py`, `run_nightly.py` | Nightly job, decisions and outcome checks |
| Evaluation | `evaluation.py`, `retail.py` | Grades the agent, and tests the risk model on real data |
| Dashboard | `app.py` | Risk list, agent reasoning and approvals |

## Basics

**What the agent does.** For each risky customer, the LLM chooses from six read-only
tools: profile, usage, payments, tickets, comparison with other customers, and past
actions. It must cite the tools it used, and it has at most six LLM calls. It can also
decide to do nothing, because contacting a happy customer can backfire.

**What it cannot do.** It cannot change data or contact anyone. A person approves every
proposal, and no real messages are sent.

**How outcomes are checked.** One in five approved actions is held out at random. That
gives a comparison group, so you can tell whether an action helped or the customer
would have stayed anyway.

**The customers are simulated.** Their true reasons for leaving are kept in a separate
file that the agent cannot open, which makes it possible to grade its answers.

### Results

Finding the right reason for 50 simulated customers whose true reason is known, using
`gemini-3.5-flash-lite`:

| Method | Right reason (95% interval) | LLM calls | Tokens |
|---|---|---|---|
| Fixed rules | 41 of 50, 82% (69% to 90%) | 0 | 0 |
| Single LLM prompt with all the data | 49 of 50, 98% (90% to 100%) | 1 | 1,922 |
| Agent | 49 of 50, 98% (90% to 100%) | 2 | 3,374 |

Reading support tickets lets the LLM beat rules based on numbers alone. The agent is no
more accurate than a single prompt here, and uses about 75% more tokens. All the data
for one customer fits in one prompt, and simulated tickets are clearer than real ones,
so expect lower scores on real customers.

Risk model on real data ([UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
2,780 customers in the test period; churn means no purchase in the next 90 days):

| Method | AUC (95% interval) |
|---|---|
| Rule: longest since last order | 0.656 (0.636 to 0.676) |
| Logistic regression (chosen) | 0.763 (0.745 to 0.780) |

### Screenshots

The agent's reasoning for one customer:

![Agent reasoning](docs/reasoning.png)

Proposals waiting for approval:

![Approvals](docs/approvals.png)

## Steps to run

You need Git and Python 3.12 or newer.

### 1. Install

**Windows (PowerShell)**

```powershell
git clone https://github.com/IkhanJMI/Customer-Churn-Agent.git
cd Customer-Churn-Agent
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If Windows blocks the activation script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first. If creating the environment
fails, move the folder somewhere with a short path, such as `C:\projects`.

**macOS / Linux**

```bash
git clone https://github.com/IkhanJMI/Customer-Churn-Agent.git
cd Customer-Churn-Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Look around without an API key

```bash
python -m churn_agent demo
python -m streamlit run app.py
```

Open http://localhost:8501. The demo uses fixed rules instead of the LLM, and has 90
days of past actions and outcomes.

### 3. Run the agent with your own key

1. Copy `.env.example` to `.env`.
2. Add a free key from [Google AI Studio](https://aistudio.google.com/apikey) or
   [Groq](https://console.groq.com/keys). For Groq, also set `LLM_PROVIDER=groq`.
   [Ollama](https://ollama.com) works without a key, using `LLM_PROVIDER=ollama`.
3. Run:

```bash
python -m churn_agent init
python -m churn_agent train
python run_nightly.py
python -m streamlit run app.py
```

Never commit `.env`. Git ignores it. Free services may use what you send to improve
their products, so use only simulated data.

### 4. Run it every night

```bash
python -m churn_agent schedule --time 21:07
```

This adds a job to Windows Task Scheduler. If the computer is off at that time, the job
runs later and catches up. Use `--remove` to stop it. On macOS and Linux, the command
prints a line to add to cron.

### Other commands

| Command | What it does |
|---|---|
| `python -m churn_agent status` | Summarises the data |
| `python -m churn_agent evaluate-agent` | Repeats the agent evaluation; continues where it stopped if the free limit runs out |
| `python -m churn_agent evaluate-real` | Repeats the risk model test on the UCI data (46 MB download) |
| `python -m pytest` | Runs the tests |

## Data credit

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is downloaded and
cleaned by the code, not included in this repo.
