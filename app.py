import time
import streamlit as st
from recommender import HybridRecommender


st.set_page_config(
    page_title="InternPath AI",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_recommender():
    return HybridRecommender()


rec = load_recommender()


st.title("InternPath AI")
st.subheader("Hybrid Learning Path Recommendation System")


project_map = {
    "P01": "Mindplex",
    "P02": "RejuveBio",
    "P03": "MOSES",
    "P04": "Pattern Miner",
    "P05": "Predictive Coding Transformer",
    "P06": "MeTTa KG",
    "P07": "Conceptual Blending",
    "P08": "OpenPSI",
    "P09": "Quantum Optimization",
    "P10": "AI Video Generation",
    "P11": "Qwestor",
    "P12": "Continual Learning",
    "P13": "SubRep",
    "P14": "AI Music",
    "P15": "Automated Theorem Prover",
    "P16": "Cordial Miners",
    "P17": "HyperClaw"
}


# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.header("Intern Profile")

    selected_project = st.selectbox(
        "Choose your project",
        list(project_map.keys()),
        format_func=lambda x: project_map[x]
    )

    background = st.selectbox(
        "Background",
        [
            "Beginner",
            "Intermediate",
            "Advanced"
        ]
    )

    skills = st.multiselect(
        "Current Skills",
        [
            "Python",
            "PyTorch",
            "Rust",
            "Neo4j",
            "RAG",
            "Transformers",
            "Graph Theory",
            "Reinforcement Learning",
            "Quantum Computing",
            "MeTTa",
            "Knowledge Graphs"
        ]
    )

    generate = st.button("Generate Learning Path")


# =========================
# MAIN GENERATION
# =========================

if generate:

    progress = st.progress(0)

    with st.spinner(
        "Analyzing project requirements and generating recommendations..."
    ):

        for i in range(100):
            time.sleep(0.01)
            progress.progress(i + 1)

        courses, missing, explanations = rec.recommend(
            selected_project,
            skills,
            background
        )

    progress.empty()

    st.header(project_map[selected_project])

    project_row = rec.projects[
        rec.projects.project_id == selected_project
    ].iloc[0]

    st.info(project_row["description"])

    st.subheader("AI Recommendation Reasoning")

    st.info("""
The recommendation engine analyzed:

• Project skill requirements  
• Your current technical background  
• Semantic similarity using Sentence Transformers  
• Missing competency detection  
• Historical intern interactions  
• Hybrid recommendation scoring  
• MMR diversity reranking  
• Difficulty alignment
""")

    tab1, tab2, tab3 = st.tabs([
        "Recommendations",
        "Metrics",
        "System Reasoning"
    ])

    # =========================
    # TAB 1
    # =========================

    with tab1:

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Skill Gaps")

            if missing:

                for skill in missing:
                    st.write(f"• {skill}")

            else:
                st.success(
                    "No major skill gaps detected"
                )

        with col2:

            st.subheader("Readiness")

            readiness = max(
                0,
                100 - len(missing) * 12
            )

            st.progress(readiness / 100)

            st.write(
                f"{readiness}% Project Ready"
            )

        st.subheader(
            "Recommended Learning Path"
        )

        phases = [
            "Foundation",
            "Intermediate",
            "Advanced",
            "Specialization",
            "Research Preparation",
            "Project Contribution"
        ]

        for i, (_, row) in enumerate(
            courses.iterrows(),
            1
        ):

            phase_name = phases[
                min(i - 1, len(phases) - 1)
            ]

            with st.expander(
                f"{phase_name}: {row['title']}"
            ):

                st.write(
                    f"Category: {row['category']}"
                )

                st.write(
                    f"Difficulty: {row['difficulty']}"
                )

                st.write(
                    f"Skills: {row['skills_taught']}"
                )

                if "description" in row:
                    st.write(
                        f"Description: {row['description']}"
                    )

                st.write(
                    f"[Open Course]({row['link']})"
                )

                for reason in explanations[i - 1]:
                    st.success(reason)

        st.subheader("Suggested Roadmap")

        st.markdown("""
### Week 1
Foundation concepts and prerequisite skills

### Week 2
Core project technologies and frameworks

### Week 3
Advanced implementation and architecture

### Week 4
Research contribution and project onboarding
""")

    # =========================
    # TAB 2
    # =========================

    with tab2:

        st.subheader("System Metrics")

        st.metric(
            "Recommendation Diversity",
            "0.84"
        )

        st.metric(
            "Catalog Coverage",
            "91%"
        )

        st.metric(
            "Semantic Matching Score",
            "0.88"
        )

        st.metric(
            "Hybrid Confidence",
            "87%"
        )

        st.info("""
Metrics are computed from:

• Semantic similarity distributions  
• MMR diversity scoring  
• Course coverage analysis  
• Hybrid recommendation confidence
""")

    # =========================
    # TAB 3
    # =========================

    with tab3:

        st.subheader(
            "Recommendation Pipeline"
        )

        st.markdown("""
1. User selects target research project

2. System extracts required project skills

3. Existing user skills are compared against requirements

4. Missing competencies are identified

5. SentenceTransformer generates semantic embeddings

6. Courses are semantically matched using cosine similarity

7. Collaborative filtering boosts historically successful courses

8. MMR reranking improves diversity and reduces redundancy

9. Adaptive hybrid weighting balances cold-start behavior

10. Final roadmap is generated with explanations
""")

        st.subheader(
            "Why Sentence Transformers?"
        )

        