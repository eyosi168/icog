# InternPath AI

## Hybrid Learning Path Recommendation System for AI Research Internships

InternPath AI is a hybrid recommendation system designed to generate personalized learning pathways for interns joining advanced AI research and engineering projects.

The system combines semantic embeddings, collaborative filtering, adaptive weighting, and diversity-aware ranking to recommend the most relevant learning resources based on project requirements and intern skill gaps.

---

# Problem Statement

Research organizations and advanced AI labs often assign interns to highly specialized projects involving:

- AGI systems
- Symbolic AI
- Knowledge graphs
- Deep learning
- Reinforcement learning
- Blockchain systems
- Quantum computing
- Neuro-symbolic reasoning

New interns frequently struggle with:
- identifying prerequisite knowledge
- selecting the right learning resources
- understanding project skill requirements
- handling cold-start onboarding

InternPath AI addresses this by automatically generating structured learning paths tailored to:
- selected project
- current skill level
- missing technical skills
- historical intern learning patterns

---

# Core Features

## Hybrid Recommendation Engine

The system combines multiple recommendation approaches:

### 1. Content-Based Filtering
Uses semantic similarity between:
- project requirements
- missing skills
- course descriptions

Implemented using:
- Sentence Transformers
- cosine similarity

---

### 2. Collaborative Filtering
Uses historical interaction data between:
- interns
- projects
- courses

to boost highly useful learning resources.

---

### 3. Adaptive Weighting

Cold-start users:
- 90% content-based
- 10% collaborative

Warm-start users:
- 60% content-based
- 40% collaborative

This improves recommendation robustness.

---

### 4. Diversity-Aware Ranking (MMR)

Maximal Marginal Relevance (MMR) reduces repetitive recommendations by increasing diversity across:
- domains
- skills
- learning topics

---

# System Workflow

1. Intern selects target project
2. Intern selects current skills
3. System identifies missing skills
4. Missing skills converted into semantic embeddings
5. Similarity search retrieves relevant courses
6. Collaborative filtering reranks results
7. MMR improves diversity
8. Structured learning roadmap generated

---

# Tech Stack

## Backend
- Python
- Pandas
- NumPy
- Scikit-learn

## Machine Learning
- Sentence Transformers
- Cosine Similarity
- Hybrid Recommendation Logic

## Frontend
- Streamlit

---

# Dataset Structure

## projects.csv
Contains:
- project metadata
- descriptions
- required skills
- domains

## courses.csv
Contains:
- course descriptions
- skills taught
- difficulty levels
- semantic learning metadata

## interactions.csv
Synthetic interaction dataset containing:
- project-course ratings
- historical learning patterns

---

# Evaluation Metrics

The system evaluates recommendation quality using:

- Precision@K
- Recall@K
- Coverage
- Diversity

---

# Cold Start Strategy

InternPath AI is optimized for cold-start recommendation scenarios using:
- semantic embeddings
- metadata-driven retrieval
- adaptive hybrid weighting

This allows effective recommendations even when users have no interaction history.

---

# Example Recommendation

Selected Project:
Qwestor

Known Skills:
- Python
- RAG

Detected Missing Skills:
- LangGraph
- Agent Systems
- Knowledge Graphs

Recommended Courses:
- LangGraph and AI Agents
- Advanced RAG Architectures
- Knowledge Graph Reasoning
- Multi-Agent Systems Engineering

---

# Future Improvements

- Real vector database integration
- Reinforcement learning reranking
- Knowledge graph recommendation expansion
- Online feedback learning
- Personalized difficulty adaptation
- Real-time analytics dashboard

---

# Research Value

This project demonstrates practical applications of:
- hybrid recommendation systems
- semantic retrieval
- cold-start handling
- AI onboarding systems
- educational recommendation pipelines

within advanced AI research environments.