import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class HybridRecommender:

    def __init__(self):

        self.projects = pd.read_csv("data/projects.csv")
        self.courses = pd.read_csv("data/courses.csv")
        self.interactions = pd.read_csv("data/interactions.csv")

        # semantic embedding model
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self._prepare()

    def _prepare(self):

        # richer semantic text
        self.courses["text"] = (
            self.courses["title"].fillna("") + " " +
            self.courses["description"].fillna("") + " " +
            self.courses["skills_taught"].fillna("") + " " +
            self.courses["category"].fillna("")
        )

        # PRECOMPUTED embeddings
        self.course_embeddings = self.model.encode(
            self.courses["text"].tolist(),
            convert_to_numpy=True
        )

    # -----------------------------
    # CONTENT BASED FILTERING
    # -----------------------------
    def content_score(self, project_text):

        query_embedding = self.model.encode(
            [project_text],
            convert_to_numpy=True
        )

        similarities = cosine_similarity(
            query_embedding,
            self.course_embeddings
        ).flatten()

        return similarities

    # -----------------------------
    # COLLABORATIVE FILTERING
    # -----------------------------
    def collaborative_score(self, project_id):

        relevant = self.interactions[
            self.interactions["project_id"] == project_id
        ]

        scores = {}

        for course in self.courses["course_id"]:

            ratings = relevant[
                relevant["course_id"] == course
            ]["rating"]

            scores[course] = (
                ratings.mean()
                if len(ratings) > 0
                else 0
            )

        return np.array([
            scores[c]
            for c in self.courses["course_id"]
        ])

    # -----------------------------
    # ADAPTIVE WEIGHTS
    # -----------------------------
    def adaptive_weights(self, project_id):

        interaction_count = len(
            self.interactions[
                self.interactions["project_id"] == project_id
            ]
        )

        # sparse project
        if interaction_count < 15:
            return 0.9, 0.1

        # medium
        elif interaction_count < 40:
            return 0.75, 0.25

        # rich interaction history
        else:
            return 0.6, 0.4

    # -----------------------------
    # MMR DIVERSITY
    # -----------------------------
    def mmr_rerank(
        self,
        scores,
        embeddings,
        top_n=6,
        lambda_param=0.7
    ):

        selected = []
        candidates = list(range(len(scores)))

        first = np.argmax(scores)

        selected.append(first)
        candidates.remove(first)

        while len(selected) < top_n and candidates:

            mmr_scores = []

            for candidate in candidates:

                relevance = scores[candidate]

                diversity = max([
                    cosine_similarity(
                        [embeddings[candidate]],
                        [embeddings[selected_item]]
                    )[0][0]
                    for selected_item in selected
                ])

                mmr = (
                    lambda_param * relevance
                    -
                    (1 - lambda_param) * diversity
                )

                mmr_scores.append((candidate, mmr))

            best = max(
                mmr_scores,
                key=lambda x: x[1]
            )[0]

            selected.append(best)
            candidates.remove(best)

        return selected

    # -----------------------------
    # MAIN RECOMMENDATION
    # -----------------------------
    def recommend(
        self,
        project_id,
        known_skills,
        background="Intermediate",
        top_n=6
    ):

        filtered = self.projects[
            self.projects["project_id"]
            .astype(str)
            .str.strip()
            ==
            str(project_id).strip()
        ]

        if filtered.empty:
            raise ValueError(
                f"Project ID {project_id} not found"
            )

        project = filtered.iloc[0]

        required = [
            s.strip()
            for s in project.required_skills.split(",")
        ]

        missing = [
            s for s in required
            if s not in known_skills
        ]

        # semantic project query
        project_text = (
            project["description"] + " " +
            " ".join(missing)
        )

        content = self.content_score(project_text)

        collab = self.collaborative_score(project_id)

        # adaptive hybrid fusion
        content_weight, collab_weight = (
            self.adaptive_weights(project_id)
        )

        final_scores = (
            content_weight * content
            +
            collab_weight * collab
        )

        # beginner penalty
        if background == "Beginner":

            advanced_penalty = (
                self.courses["difficulty"]
                .fillna("Intermediate")
                .apply(
                    lambda x:
                    -0.15
                    if x == "Advanced"
                    else 0
                )
            )

            final_scores += advanced_penalty

        # diversity reranking
        selected = self.mmr_rerank(
            final_scores,
            self.course_embeddings,
            top_n=top_n
        )

        recommendations = self.courses.iloc[selected]

        explanations = []

        for _, row in recommendations.iterrows():

            matched = [
                s for s in missing
                if s.lower()
                in row["skills_taught"].lower()
            ]

            project_interactions = self.interactions[
                (self.interactions["project_id"] == project_id)
                &
                (self.interactions["course_id"] == row["course_id"])
            ]

            avg_rating = (
                round(project_interactions["rating"].mean(), 1)
                if len(project_interactions) > 0
                else None
            )

            reason = []

            if matched:
                reason.append(
                    f"matches missing skills: {', '.join(matched)}"
                )

            if avg_rating:
                reason.append(
                    f"highly rated by past interns ({avg_rating}/5)"
                )

            explanations.append(reason)

        return recommendations, missing, explanations