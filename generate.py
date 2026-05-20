import pandas as pd
import random

interns = pd.read_csv("data/intern_profiles.csv")
courses = pd.read_csv("data/courses.csv")

rows = []

for _, intern in interns.iterrows():
    sampled = random.sample(list(courses.course_id), 10)

    for c in sampled:
        rows.append({
            "intern_id": intern["intern_id"],
            "project_id": intern["target_project"],
            "course_id": c,
            "rating": random.randint(3, 5)
        })

df = pd.DataFrame(rows)
df.to_csv("data/interactions.csv", index=False)

print("generated")