import json
import os
import re
import time
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, ValidationError

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"


## GOLDEN SETS (15 Support Tickets + 5 Resume Paragraphs)
TICKETS = [
    {"text": "I was charged twice for my Pro plan this month. Refund immediately!", "category": "Billing", "priority": "High"},
    {"text": "API returns 502 Bad Gateway on every production checkout call.", "category": "Technical", "priority": "High"},
    {"text": "Forgot my password and the reset link expired.", "category": "Account", "priority": "Medium"},
    {"text": "Where can I download last year's GST tax invoice?", "category": "Billing", "priority": "Low"},
    {"text": "Our entire team is locked out after SSO configuration failed.", "category": "Account", "priority": "High"},
    {"text": "Webhook events are delayed by 15 minutes in staging.", "category": "Technical", "priority": "Medium"},
    {"text": "Please update the billing email address on our workspace.", "category": "Billing", "priority": "Low"},
    {"text": "How do I change my profile display name?", "category": "Account", "priority": "Low"},
    {"text": "Database connection pool keeps timing out under normal load.", "category": "Technical", "priority": "High"},
    {"text": "Card declined when renewing annual subscription; service pauses tonight.", "category": "Billing", "priority": "High"},
    {"text": "Dark mode toggle flickers slightly on Firefox.", "category": "Technical", "priority": "Low"},
    {"text": "Need to transfer workspace ownership to a new admin.", "category": "Account", "priority": "Medium"},
    {"text": "Can you explain the difference between Starter and Growth tiers?", "category": "Billing", "priority": "Low"},
    {"text": "CSV export fails with encoding error on Tamil characters.", "category": "Technical", "priority": "Medium"},
    {"text": "Suspicious login alert from an unknown IP—freeze my account!", "category": "Account", "priority": "High"},
]

RESUMES = [
    {
        "text": "Arun Kumar is a Backend Engineer with 4 years of experience building APIs in Python, FastAPI, and PostgreSQL.",
        "expected": {"name": "Arun Kumar", "skills": ["Python", "FastAPI", "PostgreSQL"], "years_experience": 4},
    },
    {
        "text": "Priya Nair has worked for 6 years as a Cloud Architect specializing in AWS, Docker, and Kubernetes.",
        "expected": {"name": "Priya Nair", "skills": ["AWS", "Docker", "Kubernetes"], "years_experience": 6},
    },
    {
        "text": "Rahul Sharma, a frontend developer for 2 years, builds responsive web apps using React, TypeScript, and CSS.",
        "expected": {"name": "Rahul Sharma", "skills": ["React", "TypeScript", "CSS"], "years_experience": 2},
    },
    {
        "text": "Meera Iyer brings 5 years of data engineering expertise across SQL, Spark, and Python.",
        "expected": {"name": "Meera Iyer", "skills": ["SQL", "Spark", "Python"], "years_experience": 5},
    },
    {
        "text": "Vikram Das is a fresh graduate (0 years experience) skilled in Java, Git, and Linux.",
        "expected": {"name": "Vikram Das", "skills": ["Java", "Git", "Linux"], "years_experience": 0},
    },
]


## Storing 3 PROMPT VERSIONS AS FILES & MEASURE ACCURACY (Temperature = 0)

PROMPTS = {
    "prompt_v1.txt": "Classify this support ticket into a category and priority:\n{ticket}",
    "prompt_v2.txt": (
        "Role: You are a senior SaaS support triage specialist.\n"
        "Task: Classify the customer ticket into Category and Priority.\n"
        "Constraints:\n"
        "- Category must be strictly one of: Billing, Technical, Account.\n"
        "- Priority must be strictly one of: High, Medium, Low.\n"
        "- High = outage, security risk, lockout, or urgent payment failure. Medium = partial feature bug or access delay. Low = routine question or cosmetic issue.\n"
        "Output format: Return ONLY valid JSON like {{\"category\": \"Billing\", \"priority\": \"High\"}} with no extra text.\n"
        "Ticket: {ticket}"
    ),
    "prompt_v3.txt": (
        "Role: Senior SaaS support triage specialist.\n"
        "Task: Output ONLY JSON {{\"category\": \"Billing|Technical|Account\", \"priority\": \"High|Medium|Low\"}}.\n\n"
        "Examples:\n"
        "Ticket: \"Production API is down with 500 errors.\" -> {{\"category\": \"Technical\", \"priority\": \"High\"}}\n"
        "Ticket: \"How do I download my March receipt?\" -> {{\"category\": \"Billing\", \"priority\": \"Low\"}}\n"
        "Ticket: \"Cannot add a new team member to our org.\" -> {{\"category\": \"Account\", \"priority\": \"Medium\"}}\n\n"
        "Ticket: \"{ticket}\" ->"
    ),
}

for filename, content in PROMPTS.items():
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)

def ask_llm(prompt: str, temperature: float = 0.0, top_p: float = 1.0, json_mode: bool = False) -> str:
    kwargs = {
        "model": MODEL,
        "temperature": temperature,
        "top_p": top_p,
        "messages": [{"role": "user", "content": prompt}],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    res = client.chat.completions.create(**kwargs)
    time.sleep(0.4)  
    return (res.choices[0].message.content or "").strip()

print(" 1: Ticket Classification Accuracy (15 Tickets, temp=0)")
for version, filename in [("v1", "prompt_v1.txt"), ("v2", "prompt_v2.txt"), ("v3", "prompt_v3.txt")]:
    template = open(filename, encoding="utf-8").read()
    correct = 0
    for item in TICKETS:
        raw = ask_llm(template.format(ticket=item["text"]), temperature=0.0)
        ## Checking if both category and priority match
        if item["category"].lower() in raw.lower() and item["priority"].lower() in raw.lower():
            correct += 1
    pct = round((correct / len(TICKETS)) * 100)
    print(f"{version}: {correct}/{len(TICKETS)} ({pct}%)")


## CHAIN-OF-THOUGHT (CoT) ON 5 WORD PROBLEMS

WORD_PROBLEMS = [
    ("A bakery makes 120 croissants. It sells 3/5 in the morning, bakes 35 more at noon, and sells half of the total remaining in the afternoon. How many are left?", "41"),
    ("Train A leaves at 9:00 AM at 60 km/h. Train B leaves the same station at 10:00 AM at 90 km/h in the same direction. At what hour (PM) does Train B catch Train A?", "12"),
    ("If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets?", "5"),
    ("A shirt costs $40 after a 20% discount. What was the original price in dollars?", "50"),
    ("Ravi is twice as old as his sister. In 6 years, the sum of their ages will be 42. How old is Ravi now?", "20"),
]

print("\n 2. Chain-of-Thought (5 Word Problems) ")
no_cot_correct = cot_correct = 0
for q, ans in WORD_PROBLEMS:
    r_plain = ask_llm(f"{q} Reply with only the final number.", temperature=0.0)
    r_cot = ask_llm(f"{q} Let's think step by step, then end with 'Answer: <number>'.", temperature=0.0)
    if ans in re.findall(r"\d+", r_plain)[-1:]:
        no_cot_correct += 1
    if ans in re.findall(r"\d+", r_cot)[-1:]:
        cot_correct += 1

print(f"Without 'think step by step': {no_cot_correct}/5")
print(f"With 'think step by step':    {cot_correct}/5")


## SAMPLING: TEMPERATURE (0, 0.7, 1.2) & TOP-P (0.3 vs 0.95)

print("\n 3. Sampling Parameters (5 Runs Each) ")
creative_prompt = "Write a one-sentence tagline for a coffee shop inside a space station."

for temp in [0.0, 0.7, 1.2]:
    outputs = [ask_llm(creative_prompt, temperature=temp) for _ in range(5)]
    unique_count = len(set(outputs))
    print(f"Temperature {temp}: {unique_count}/5 unique outputs | Sample: {outputs[0]}")

for tp in [0.3, 0.95]:
    outputs = [ask_llm(creative_prompt, temperature=1.0, top_p=tp) for _ in range(5)]
    unique_count = len(set(outputs))
    print(f"Top-p {tp} (temp=1.0): {unique_count}/5 unique outputs | Sample: {outputs[0]}")


## STRUCTURED EXTRACTION + PYDANTIC VALIDATION (Plain vs JSON Mode)

class CandidateSchema(BaseModel):
    name: str
    skills: list[str]
    years_experience: int

print("\n 4.Pydantic Validation (Plain vs JSON Mode)")
plain_invalid = json_mode_invalid = 0

for r in RESUMES:
    # Without JSON mode
    raw_plain = ask_llm(
        f"Extract name, skills, and years_experience from this text:\n{r['text']}",
        temperature=0.0,
        json_mode=False,
    )
    try:
        CandidateSchema.model_validate_json(raw_plain)
    except (ValidationError, ValueError):
        plain_invalid += 1

    # With JSON mode
    raw_json = ask_llm(
        f'Extract JSON with keys "name" (str), "skills" (list of str), and "years_experience" (int) from:\n{r["text"]}',
        temperature=0.0,
        json_mode=True,
    )
    try:
        CandidateSchema.model_validate_json(raw_json)
    except (ValidationError, ValueError):
        json_mode_invalid += 1

print(f"Plain: {plain_invalid}/5 invalid JSON | JSON mode: {json_mode_invalid}/5 invalid")

