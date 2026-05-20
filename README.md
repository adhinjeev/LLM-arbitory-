# LLM Output Arbitration System

The **LLM Output Arbitration System** is a powerful multi-agent validation pipeline. It is designed to rigorously evaluate LLM-generated outputs by passing them through specialized specialist critics and a master adjudicator, producing a structured and authoritative final verdict on quality.

## High-Level Architecture (Fan-out Graph Routing)

This system uses a **LangGraph StateGraph** to manage the execution state of the arbitration process. The workflow utilizes a **Fan-out/Fan-in** concurrency model for high efficiency and robust decision-making.

### Pipeline Topology

1. **Fan-out to Parallel Critics**:
   When an output is submitted, the system simultaneously dispatches it to three distinct critic agents. Because they run in parallel, latency is drastically reduced.
   - **Factual Accuracy Critic**: Powered by **OpenAI GPT-4o**.
   - **Logical Consistency Critic**: Powered by **Anthropic Claude Sonnet**.
   - **Completeness Critic**: Powered by a local **Ollama (Llama 3)** instance.

2. **Fan-in & Conflict Detection**:
   Once all three critics return their structured reports (or fallback gracefully if an API fails), the pipeline funnels into a `conflict_detector` node. This node evaluates all findings to flag structural disagreements, such as a high divergence in scores or isolated critical issues.

3. **Conditional Routing**:
   - **Short-circuit Auto-pass**: If all three critics give a perfect 5/5 score with zero issues and high confidence, the system bypasses the adjudicator and issues an immediate, low-latency "Approve" verdict.
   - **Adjudicator (GPT-4o)**: If any flaws or conflicts are detected, the reports are forwarded to the Master Adjudicator, which synthesizes the findings, resolves disagreements, and generates a definitive 1-10 overall score and a final recommendation (approve/revise/reject).

## Setup Instructions

1. **Ensure Python 3.11+ is installed.**
2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Set up Environment Variables**:
   Copy the provided `.env.example` file to create your own `.env` file:
   ```bash
   cp .env.example .env
   ```
   Open the `.env` file and populate it with your actual API keys:
   - `OPENAI_API_KEY`
   - `ANTHROPIC_API_KEY`
   - *(Optional)* Override Ollama configuration if you run it on a different host.

## Usage Instructions

The system consists of two main components: a headless FastAPI backend and a Streamlit dashboard (Verdict Explorer).

### 1. Starting the FastAPI Server
To run the arbitration pipeline backend, execute the following command in your terminal:
```bash
uvicorn app:app --port 8000
```
This will start the server at `http://127.0.0.1:8000`.

**Key Endpoints**:
- `POST /v1/arbitrate`: Submit a `prompt` and `llm_output` JSON payload to trigger the multi-agent arbitration pipeline.
- `GET /v1/analytics`: Retrieve aggregate telemetry from the historic audit trail.
- `GET /v1/runs/{run_id}`: Fetch a specific past arbitration run.
- `GET /health`: Liveness check.

*You can view the full interactive API documentation by visiting `http://127.0.0.1:8000/docs` in your browser.*

### 2. Starting the Streamlit UI (Verdict Explorer)
In a separate terminal window, launch the interactive user interface:
```bash
streamlit run ui.py
```
This will open the Verdict Explorer dashboard in your default web browser, usually at `http://localhost:8501`. 

From the dashboard, you can:
- **Submit New Outputs**: Use the "Arbitrate New Output" interface to manually paste prompts and LLM responses and watch the pipeline evaluate them in real-time.
- **View Audit Trail**: Browse historic runs, read detailed critic reports, and review final adjudicator synthesis.
- **Dashboard Analytics**: View KPIs, verdict distributions, and score histograms based on past evaluations.
