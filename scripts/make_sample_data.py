"""Generate data/sample_jobs.csv and evals/queries.sample.json (synthetic, for smoke tests only)."""
import csv
import json
import random
from pathlib import Path

random.seed(7)
ROOT = Path(__file__).resolve().parent.parent

FAMILIES = {
    "llm_agents": dict(
        titles=["LLM Agent Engineer", "AI Engineer (Agents)", "Applied AI Intern", "Conversational AI Developer"],
        skills=["Python, LLMs, tool calling, FastAPI", "Python, agents, prompt engineering, structured outputs", "LLM APIs, function calling, evals, Pydantic"],
        desc=[
            "Build assistants that call tools, remember context across turns and return structured JSON. You will prompt, evaluate and harden LLM behaviour in production.",
            "Design chatbots that plan multi-step tasks, call internal APIs and recover from model errors. Experience with prompt design and output validation is key.",
            "Own agent workflows end to end: tool schemas, memory of the conversation, guardrails and measuring answer quality with test sets.",
        ],
    ),
    "search_rag": dict(
        titles=["Search Engineer", "Applied Scientist, Retrieval", "RAG Engineer Intern", "ML Engineer, Recommendations"],
        skills=["embeddings, vector search, Postgres, Python", "semantic search, ranking, RAG, evaluation", "retrieval, reranking, pgvector, SQL"],
        desc=[
            "Help users find the right documents by meaning rather than exact words. Work on embeddings, hybrid retrieval, ranking and offline evaluation of search quality.",
            "Build retrieval-augmented generation pipelines over large changing corpora. Chunking, vector indexes, re-ranking and relevance metrics are your daily tools.",
            "Improve how we match people to items: candidate generation, ranking models and personalisation from user behaviour.",
        ],
    ),
    "backend_python": dict(
        titles=["Backend Engineer (Python)", "Software Engineer, APIs", "SDE Intern, Backend", "Python Developer"],
        skills=["Python, Django, PostgreSQL, REST", "FastAPI, SQL, Redis, Docker", "Python, microservices, AWS, SQL"],
        desc=[
            "Design database schemas and REST services that stay reliable under load. You will write queries, add caching and ship features behind tests.",
            "Own backend services in Python, from table design to deployment. Monitoring, on-call and clean API contracts matter here.",
            "Build and scale APIs for a consumer product; optimise slow SQL and keep the system observable.",
        ],
    ),
    "data_analyst": dict(
        titles=["Data Analyst", "Business Analyst Intern", "Analytics Associate", "BI Developer"],
        skills=["SQL, Excel, Power BI, dashboards", "SQL, Tableau, statistics, storytelling", "Excel, Power BI, SQL, reporting"],
        desc=[
            "Turn raw numbers into dashboards that leadership uses weekly. You will write SQL, build Power BI reports and explain trends to non-technical teams.",
            "Analyse customer and sales data, define KPIs and present findings. Strong SQL and spreadsheet skills required.",
            "Support decision making with reports, ad-hoc analysis and clear visualisations.",
        ],
    ),
    "frontend": dict(
        titles=["Frontend Engineer", "React Developer", "UI Engineer Intern", "Web Developer"],
        skills=["React, TypeScript, CSS, Vite", "JavaScript, React, accessibility, Tailwind", "TypeScript, Next.js, testing"],
        desc=[
            "Build fast, accessible interfaces in React and TypeScript. You will turn designs into components and own performance of the web app.",
            "Craft responsive web experiences, work closely with designers and write component tests.",
            "Develop user-facing features with modern JavaScript tooling and keep the UI consistent.",
        ],
    ),
    "devops": dict(
        titles=["DevOps Engineer", "Cloud Engineer", "Site Reliability Engineer", "Platform Engineer Intern"],
        skills=["Docker, Kubernetes, AWS, Terraform", "CI/CD, Linux, monitoring, cloud", "Kubernetes, GCP, Prometheus, scripting"],
        desc=[
            "Automate builds and deployments, run containers on Kubernetes and keep services healthy with monitoring and alerts.",
            "Own cloud infrastructure as code, improve release pipelines and reduce incident time.",
            "Operate production systems, tune reliability and cost, and support developers with tooling.",
        ],
    ),
    "mobile": dict(
        titles=["Android Developer", "Flutter Engineer", "iOS Developer", "Mobile App Intern"],
        skills=["Kotlin, Android, Jetpack Compose", "Flutter, Dart, REST APIs", "Swift, iOS, SwiftUI"],
        desc=[
            "Build and ship mobile apps used by millions; focus on smooth UI, offline behaviour and crash-free releases.",
            "Develop cross-platform mobile features and integrate with backend APIs.",
            "Own features in our native app from design handoff to store release.",
        ],
    ),
    "qa": dict(
        titles=["QA Automation Engineer", "SDET", "Test Engineer Intern", "Quality Engineer"],
        skills=["Selenium, Python, pytest, CI", "Cypress, JavaScript, API testing", "test automation, Postman, SQL"],
        desc=[
            "Write automated tests for web and API layers, find regressions early and improve release confidence.",
            "Build test frameworks, run them in CI and triage failures with developers.",
            "Own quality for a product area: test plans, automation and bug analysis.",
        ],
    ),
    "data_engineer": dict(
        titles=["Data Engineer", "ETL Developer", "Analytics Engineer", "Big Data Intern"],
        skills=["Spark, Airflow, SQL, Python", "dbt, Snowflake, SQL, pipelines", "Kafka, Python, data warehouse"],
        desc=[
            "Build reliable batch and streaming pipelines that feed analytics and ML teams; schedule, test and monitor data jobs.",
            "Model warehouse tables, write transformations in SQL and keep data quality high.",
            "Move data between systems at scale and make it easy to query.",
        ],
    ),
    "product": dict(
        titles=["Product Manager", "Associate Product Manager", "Product Intern", "Technical Product Owner"],
        skills=["roadmapping, user research, SQL, communication", "product analytics, prioritisation, stakeholder management"],
        desc=[
            "Decide what to build next by talking to users and reading the data; write specs and work with engineers and designers.",
            "Own a product area end to end: discovery, roadmap, launch and metrics.",
            "Translate customer problems into clear requirements and measure the impact of shipped features.",
        ],
    ),
}
COMPANIES = ["Northwind Labs", "Brightloop", "Kestrel Systems", "Quanta Mart", "Lumen Health", "PaperPlane", "Orbitly", "Greenfield AI", "Tessera", "BlueMango", "Pixel & Pine", "Altair Pay"]
CITIES = ["Bengaluru", "Hyderabad", "Pune", "Gurugram", "Mumbai", "Chennai"]

rows, by_family = [], {}
n = 0
for fam, d in FAMILIES.items():
    for i in range(6):
        n += 1
        ext = f"sample-{n:03d}"
        title = d["titles"][i % len(d["titles"])]
        mode = random.choice(["onsite", "hybrid", "remote"])
        city = random.choice(CITIES)
        rows.append({
            "external_id": ext, "title": title, "company": random.choice(COMPANIES),
            "location": "Remote (India)" if mode == "remote" else city, "work_mode": mode,
            "job_type": "internship" if "intern" in title.lower() else "full-time",
            "skills": random.choice(d["skills"]), "description": d["desc"][i % len(d["desc"])],
            "url": f"https://example.com/jobs/{ext}",
        })
        by_family.setdefault(fam, []).append(ext)

(ROOT / "data").mkdir(exist_ok=True)
with open(ROOT / "data" / "sample_jobs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

queries = [
    ("I want to build chatbots that call tools and remember what users said", "llm_agents"),
    ("work on assistants powered by large language models with structured json outputs", "llm_agents"),
    ("help people find documents by meaning instead of exact words", "search_rag"),
    ("improve ranking and recommendations for users", "search_rag"),
    ("design database tables and write APIs in Python", "backend_python"),
    ("turn data into dashboards for management", "data_analyst"),
    ("build accessible web interfaces with React", "frontend"),
    ("automate deployments and run containers in the cloud", "devops"),
    ("develop apps for phones", "mobile"),
    ("write automated tests to catch regressions", "qa"),
    ("build data pipelines that feed analytics", "data_engineer"),
    ("decide what product features to build by talking to customers", "product"),
]
(ROOT / "evals").mkdir(exist_ok=True)
(ROOT / "evals" / "queries.sample.json").write_text(
    json.dumps([{"query": q, "relevant": by_family[f]} for q, f in queries], indent=2)
)
print(f"wrote {len(rows)} jobs and {len(queries)} labelled queries")
