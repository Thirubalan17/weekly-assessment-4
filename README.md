# Weekly Assessment 4 — Foundation Models, Transformers & Prompt Engineering

A hands-on repository covering foundation model benchmarks, token pricing, LLM capabilities and guardrails, NumPy/Hugging Face transformer internals, and a Groq-powered prompt engineering evaluation toolkit.

---

## Repository Structure

```text
├── Task_1.py                                  # Task 1: tiktoken token counter & monthly cost estimator
├── Task_1_Comparison_Table_&_Token_Table.docx # Task 1: Model comparison & token count report
├── Task_1_Cost_Calculation.docx               # Task 1: Monthly chat cost calculation & model recommendations
├── Task_2.docx                                # Task 2: Capabilities, cutoff, hallucination, needle test & safeguards
├── Task_3.py                                  # Task 3: Single/multi-head attention, positional encoding, BERT & GPT-2
├── Task_3_Explanation.docx                    # Task 3: Encoder-only vs decoder-only & Transformers vs RNNs
├── Task_3_positional_encoding.png             # Task 3: Generated 10x8 sinusoidal positional encoding heatmap
├── Task_4.py                                  # Task 4: Ticket classification, CoT, sampling & Pydantic JSON mode
├── Task_4_Output.txt                          # Task 4: Recorded terminal benchmark output
├── prompt_v1.txt                              # Task 4: Basic zero-shot prompt
├── prompt_v2.txt                              # Task 4: Role / Constraints / JSON format prompt
├── prompt_v3.txt                              # Task 4: Few-shot prompt (3 examples)
└── README.md
```

---

## Setup & Installation (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com
   cd weekly-assessment-4
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once and re-run the activate command.)*

3. **Install required dependencies:**
   ```powershell
   pip install tiktoken numpy matplotlib transformers torch groq pydantic python-dotenv
   ```

---

## Getting Your Groq API Key (Required for Task 4)

**Task 4 (`Task_4.py`)** uses the Groq API (`openai/gpt-oss-20b`) to run live evaluations across prompt versions, Chain-of-Thought reasoning, sampling settings, and JSON mode validation. *(Note: `Task_1.py` and `Task_3.py` run offline without an API key.)*

1. Visit the [GroqCloud Console](https://groq.com "GroqCloud Console") and sign in or create a free account.
2. Open **API Keys** from the left sidebar and click **Create API Key**.
3. Name the key (e.g., `weekly-assessment-4`), copy the generated `gsk_...` key immediately, and keep it private.
4. Create a `.env` file in the root folder in PowerShell and add your key:
   ```powershell
   Set-Content -Path .env -Value "GROQ_API_KEY=gsk_your_actual_groq_api_key_here"
   ```


---

## Overview of the Four Tasks

### Task 1: Models, Tokens, and Cost
* **Files:** `Task_1.py`, `Task_1_Comparison_Table_&_Token_Table.docx`, `Task_1_Cost_Calculation.docx`
* **Summary:**
  * Compares **GPT**, **Claude**, **Llama**, and **Gemini** families (owner, open vs. closed weights, context windows, and strengths) with official citations.
  * Counts tokens using `tiktoken` across 5 text types (sentence, paragraph, page, JSON, and a Tamil sentence) and calculates words-per-token ratios.
  * Implements `estimate_cost(input_tokens, output_tokens, price_in, price_out)` to estimate monthly spend for **1,000 chats/day** (1,500 input + 400 output tokens), evaluates **8k** vs. **128k** context fit, and recommends models for a public support bot vs. a private on-premise tool.
* **Run:**
  ```powershell
  python Task_1.py
  ```

---

### Task 2: Capabilities and Limitations Lab
* **File:** `Task_2.docx`
* **Summary:**
  * Evaluates and rates (1–5) LLM outputs across **summarisation**, **classification**, **extraction**, **translation**, and **code generation**.
  * Benchmarks **knowledge cutoff** limits, **hallucination** on a fabricated research paper (comparing baseline vs. `"Say I don't know if unsure"`), **needle-in-a-haystack** retrieval inside a long text, and **multi-step math / logic puzzles** verified by hand.
  * Outlines **5 practical safeguards** for deploying LLMs safely in business applications.

---

### Task 3: Transformer Concepts in Code
* **Files:** `Task_3.py`, `Task_3_Explanation.docx`, `Task_3_positional_encoding.png`
* **Summary:**
  * Implements **single-head self-attention** ($Q, K, V$, $\frac{QK^T}{\sqrt{d}}$, row-wise softmax) in NumPy and verifies each row of the $4 \times 4$ attention matrix sums to `1.0`.
  * Extends self-attention to **2 parallel heads**, concatenates them, and applies an output projection matrix.
  * Computes **sinusoidal positional encoding** for 10 positions and 8 dimensions and saves the heatmap to `Task_3_positional_encoding.png`.
  * Demonstrates **BERT (`fill-mask`)** and **GPT-2 (`text-generation`)** via Hugging Face pipelines, accompanied by a 6-line explanation of encoder-only vs. decoder-only models and why transformers replaced RNNs.
* **Run:**
  ```powershell
  python Task_3.py
  ```

---

### Task 4: Prompt Engineering Toolkit (Powered by Groq)
* **Files:** `Task_4.py`, `Task_4_Output.txt`, `prompt_v1.txt`, `prompt_v2.txt`, `prompt_v3.txt`
* **Summary & Recorded Results (from `Task_4_Output.txt`):**
  * **Ticket Classification (`15` golden tickets at `temperature=0.0`):**
    * `v1` (`prompt_v1.txt` — basic): **7/15 (47%)**
    * `v2` (`prompt_v2.txt` — Role + Constraints + JSON format): **9/15 (60%)**
    * `v3` (`prompt_v3.txt` — 3 Few-Shot examples): **12/15 (80%)**
  * **Chain-of-Thought (`5` word problems):** Tested with and without `"think step by step"` (**4/5** vs. **4/5**, with CoT exposing verifiable reasoning steps).
  * **Sampling Parameters (`5` runs each):**
    * `temperature=0.0`: **1/5** unique outputs (fully deterministic)
    * `temperature=0.7` & `1.2`: **5/5** unique outputs
    * `top_p=0.3` vs. `top_p=0.95` (at `temp=1.0`): **3/5** unique vs. **5/5** unique outputs
  * **Structured Output & Pydantic Validation (`5` resume paragraphs):**
    * Plain prompt (without JSON mode): **5/5 invalid JSON**
    * Groq JSON mode (`response_format={"type": "json_object"}`): **0/5 invalid JSON**
  * **Bad Prompt Rewrites:** Demonstrates 3 before/after prompt rewrites showing clearer constraints, tone control, and structured JSON output.
* **Run:**
  ```powershell
  python Task_4.py
  ```
