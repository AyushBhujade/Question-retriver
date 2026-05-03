from openai import AzureOpenAI
import pandas as pd
import asyncio
import json
import time
import datetime
from asyncio import Semaphore
from dotenv import load_dotenv
import os

load_dotenv()

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
client = AzureOpenAI(
    api_key=AZURE_OPENAI_KEY,
    api_version="2024-12-01-preview",
    azure_endpoint="https://aceint-openai.openai.azure.com/"
)

PROMPT = """You are a technical interview knowledge base generator.

Generate {count} unique technical interview questions covering ALL of the following domains and their subtopics.

DOMAINS AND THEIR SUBTOPICS:

Frontend:
  HTML/CSS, JavaScript Core, TypeScript, React, Next.js, Vue.js, Angular,
  Browser Internals, Web Performance, Accessibility (a11y), Web Security,
  CSS Animations, Responsive Design, PWA, Web Components, Testing (Jest, Cypress)

Backend:
  REST API Design, GraphQL, Node.js, Python (Django/FastAPI/Flask),
  Java (Spring Boot), Go, Ruby on Rails, Authentication & Authorization (JWT/OAuth),
  Caching (Redis/Memcached), Message Queues (RabbitMQ/SQS), Microservices,
  WebSockets, gRPC, Rate Limiting, API Gateway, Background Jobs

Database:
  SQL (PostgreSQL, MySQL), NoSQL (MongoDB, DynamoDB, Cassandra),
  Redis, Indexing & Query Optimization, Transactions & ACID,
  Database Sharding & Partitioning, Replication, Schema Design,
  ORM, Time-series Databases, Graph Databases (Neo4j), Full-text Search

DevOps:
  Docker, Kubernetes, CI/CD (Jenkins, GitHub Actions, GitLab CI),
  Linux & Shell Scripting, AWS, Azure, GCP, Terraform, Ansible,
  Monitoring & Alerting (Prometheus, Grafana, Datadog),
  Networking (DNS, HTTP, TCP/IP, Load Balancers), Service Mesh (Istio),
  Infrastructure as Code, GitOps, SRE Practices

System Design:
  Scalability & High Availability, Load Balancing, Database Sharding,
  Distributed Systems, CAP Theorem, Consistent Hashing, Rate Limiting,
  Caching Strategies, Event-driven Architecture, CQRS & Event Sourcing,
  API Design at Scale, CDN, Distributed Caching, Saga Pattern,
  Service Discovery, Idempotency, Eventual Consistency

Machine Learning:
  Supervised Learning, Unsupervised Learning, Reinforcement Learning,
  Neural Networks & Deep Learning, CNNs, RNNs & LSTMs, Transformers,
  Model Evaluation & Metrics, Regularization, Hyperparameter Tuning,
  Bias-Variance Tradeoff, Ensemble Methods, Feature Engineering,
  Dimensionality Reduction, Anomaly Detection, Recommendation Systems

NLP:
  Text Preprocessing, Word Embeddings (Word2Vec, GloVe), BERT, GPT,
  Tokenization, Attention Mechanism, Sequence-to-Sequence Models,
  Named Entity Recognition, Sentiment Analysis, Text Classification,
  Question Answering, Summarization, Fine-tuning LLMs, Prompt Engineering

MLOps:
  Model Deployment, Model Serving (TorchServe, TFServing, BentoML),
  Model Monitoring & Drift Detection, Feature Stores,
  ML Pipelines (Kubeflow, MLflow, Airflow), CI/CD for ML,
  Model Versioning, A/B Testing Models, Data Versioning (DVC),
  Experiment Tracking, Containerizing ML Models

Data Engineering:
  Data Pipelines & ETL, Apache Spark, Apache Kafka, Apache Airflow,
  Data Warehousing (Snowflake, BigQuery, Redshift), dbt,
  Data Lake vs Data Warehouse, Batch vs Stream Processing,
  Data Quality & Validation, Schema Evolution, Change Data Capture (CDC),
  Delta Lake, Data Modeling (Star Schema, Snowflake Schema)

Cybersecurity:
  OWASP Top 10, SQL Injection, XSS, CSRF, Authentication Attacks,
  Encryption (AES, RSA, TLS/SSL), JWT Security, OAuth 2.0 & OIDC,
  Network Security, Penetration Testing, Zero Trust Architecture,
  Secret Management, Container Security, API Security, SAST & DAST

Mobile:
  React Native, Flutter, iOS (Swift), Android (Kotlin),
  Mobile Performance Optimization, Offline Storage & Sync,
  Push Notifications, Mobile Security, App State Management,
  Deep Linking, Mobile CI/CD, App Store Deployment,
  Responsive Layouts, Battery & Memory Optimization

Cloud:
  AWS (EC2, S3, Lambda, RDS, ECS, EKS, CloudFront, SQS, SNS),
  Azure (AKS, Azure Functions, Cosmos DB, Blob Storage),
  GCP (GKE, Cloud Run, BigQuery, Pub/Sub, Cloud SQL),
  Serverless Architecture, Cloud Cost Optimization,
  Multi-Cloud Strategy, Cloud Networking (VPC, Subnets, Security Groups),
  Cloud Storage Patterns, IAM & Access Control, FinOps

Generative AI:
  LLM Architecture (GPT, Claude, Gemini, LLaMA), Prompt Engineering,
  RAG System Design, Vector Databases (Pinecone, Weaviate, Qdrant),
  LangChain & LlamaIndex, Fine-tuning LLMs (LoRA, QLoRA, PEFT),
  Embeddings & Semantic Search, AI Agents & Tool Use,
  Guardrails & AI Safety, Multimodal Models, LLM Evaluation,
  LLM Deployment & Inference Optimization (vLLM, quantization),
  Context Window Management, Hallucination Mitigation

Software Development:
  Data Structures & Algorithms, Design Patterns (SOLID, Gang of Four),
  Clean Code & Code Review, Git & Version Control,
  Agile & Scrum Methodology, OOP, Functional Programming,
  Testing (Unit, Integration, E2E), Debugging & Profiling,
  Concurrency & Multithreading, Memory Management

QA & Testing:
  Manual Testing, Automated Testing, Selenium & Playwright,
  API Testing (Postman, REST Assured), Load & Performance Testing (k6, JMeter),
  Test Planning & Test Cases, Bug Reporting & Lifecycle,
  TDD & BDD, Regression Testing, Mobile Testing,
  Security Testing, Accessibility Testing, CI/CD Integration for QA

React Developer:
  React Core (useState, useEffect, useRef, useContext),
  React Performance (memo, useMemo, useCallback, lazy, Suspense),
  React Router, State Management (Redux, Zustand, Jotai, React Query),
  Custom Hooks, Component Design Patterns, Server Components,
  React Testing Library, Next.js with React, Forms (React Hook Form),
  Error Boundaries, Portals, Concurrent Mode

Data Scientist:
  Exploratory Data Analysis (EDA), Statistical Analysis & Hypothesis Testing,
  Data Cleaning & Preprocessing, Feature Engineering, Model Selection,
  Python (Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn),
  A/B Testing & Experimentation, SQL for Data Science,
  Business Metrics & KPIs, Time Series Analysis,
  Causal Inference, Bayesian Statistics

AI Engineer:
  LLM Integration & APIs (OpenAI, Anthropic, Gemini), Prompt Engineering,
  RAG System Design, Vector Database Management, Embedding Models,
  LangChain & LlamaIndex, AI Agent Design, LLM Evaluation,
  Fine-tuning & RLHF, AI Infrastructure, Context & Memory Management,
  Streaming Responses, Multi-agent Systems, Function Calling & Tool Use,
  Cost Optimization for LLM APIs

AI/ML Engineer:
  End-to-end ML Pipeline Design, Model Architecture Selection,
  Training at Scale (Distributed Training, Mixed Precision),
  Experiment Tracking (MLflow, W&B), Model Optimization (Pruning, Quantization, Distillation),
  Feature Stores (Feast, Tecton), Real-time vs Batch Inference,
  ML System Design, Data Labeling & Annotation Pipelines,
  GPU & Hardware Optimization, Model Monitoring in Production,
  Retraining Strategies, Multi-task & Transfer Learning,
  ML Fairness, Bias & Explainability (SHAP, LIME)

EXPERIENCE RANGE DEFINITIONS:
- 0-1:  Freshers, bootcamp graduates, interns
- 1-3:  Junior developers with some production experience
- 2-5:  Mid-level developers who have shipped real projects
- 4-7:  Senior developers who have led features or small teams
- 6-10: Staff/Principal engineers with architectural experience
- 8+:   Distinguished engineers, architects, technical leads

DIFFICULTY DEFINITIONS:
- easy:   Fundamental concept, anyone in that experience band should answer confidently
- medium: Requires real hands-on experience, involves trade-offs or implementation depth
- hard:   Deep expertise, edge cases, system-level thinking, production experience required

DISTRIBUTION RULES:
1. Spread questions evenly across ALL categories and subtopics — do not skip any.
2. Every subtopic under every category must appear at least once.
3. Roughly equal split across easy / medium / hard.
4. Roughly equal split across conceptual / coding / scenario question types.
5. No two questions should test the exact same concept.
6. This is batch {batch_number} — generate completely different questions from all previous batches.
7. Coding questions must specify the language or be clearly language-agnostic.
8. Scenario questions must describe a realistic production situation.
9. Answer must be complete enough for an interviewer with no prior knowledge to evaluate a candidate.
10. Answer must cover: key concepts + what a strong candidate adds + what a weak candidate misses.

OUTPUT FORMAT:
Return ONLY a valid JSON array. No explanation. No markdown. No code fences. No preamble.
Start directly with [ and end with ].

Every object must follow this EXACT structure:
[
  {{
    "question":   "exact question text as asked in a real interview",
    "answer":     "complete model answer covering key concepts, strong candidate indicators, weak candidate red flags",
    "category":   "frontend | backend | database | devops | system_design | machine_learning | nlp | mlops | data_engineering | cybersecurity | mobile | cloud | generative_ai | software_development | qa_testing | react_developer | data_scientist | ai_engineer | ai_ml_engineer",
    "subtopic":   "specific subtopic e.g. react_hooks, docker, rag, prompt_engineering, kafka, jwt_security",
    "difficulty": "easy | medium | hard",
    "experience": "0-1 | 1-3 | 2-5 | 4-7 | 6-10 | 8+"
  }}
]"""


def generate_batch(count, batch_number):
    prompt = PROMPT.format(count=count, batch_number=batch_number)

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.85
    )

    raw = response.choices[0].message.content.strip()

    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    return json.loads(raw.strip())


def generate_kb(target=10000, batch_size=50, output_file="questions.jsonl"):
    all_questions = []

    # Resume support
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_questions.append(json.loads(line))
        print(f"Resuming from {len(all_questions)} existing questions")

    batch_number = (len(all_questions) // batch_size) + 1

    while len(all_questions) < target:
        count = min(batch_size, target - len(all_questions))

        print(f"Batch {batch_number} | Generating {count} questions "
              f"| Total so far: {len(all_questions)}/{target}")

        try:
            questions = generate_batch(count, batch_number)

            with open(output_file, "a") as f:
                for q in questions:
                    q["id"]         = f"q_{len(all_questions) + 1:06d}"
                    q["created_at"] = datetime.datetime.now().isoformat()
                    f.write(json.dumps(q) + "\n")
                    all_questions.append(q)

            print(f"  ✓ {len(questions)} added | "
                  f"Total: {len(all_questions)}/{target}")

            batch_number += 1
            time.sleep(1)

        except json.JSONDecodeError as e:
            print(f"  ✗ JSON error: {e} — retrying in 3s")
            time.sleep(3)

        except Exception as e:
            print(f"  ✗ Error: {e} — retrying in 5s")
            time.sleep(5)

    print(f"\nDone — {len(all_questions)} questions saved to {output_file}")


if __name__ == "__main__":
    generate_kb(target=10000, batch_size=50, output_file="questions.jsonl")