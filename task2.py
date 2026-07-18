import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

genres = ["Action", "Comedy", "Drama", "Romance", "Thriller", "Horror", "Sci-Fi"]
directors = ["Raj", "Amit", "Karan", "Vikas", "Anurag", "Rohit", "Neeraj"]
actors = ["ActorA", "ActorB", "ActorC", "ActorD", "ActorE", "ActorF", "ActorG", "ActorH"]

rows = []

for _ in range(1000):
    genre = random.choice(genres)
    director = random.choice(directors)
    actor1 = random.choice(actors)
    actor2 = random.choice(actors)
    actor3 = random.choice(actors)

    rating = 5.0

    if genre == "Drama":
        rating += 1.2
    elif genre == "Sci-Fi":
        rating += 1.0
    elif genre == "Action":
        rating += 0.8
    elif genre == "Comedy":
        rating += 0.4
    elif genre == "Thriller":
        rating += 0.6
    elif genre == "Romance":
        rating += 0.5

    if director in ["Anurag", "Rohit"]:
        rating += 0.8

    if actor1 in ["ActorA", "ActorB"]:
        rating += 0.6

    if actor2 == "ActorC":
        rating += 0.3

    if actor3 == "ActorD":
        rating += 0.2

    rating += random.uniform(-0.8, 0.8)
    rating = max(1.0, min(10.0, round(rating, 1)))

    rows.append([genre, director, actor1, actor2, actor3, rating])

df = pd.DataFrame(
    rows,
    columns=["Genre", "Director", "Actor 1", "Actor 2", "Actor 3", "Rating"]
)

X = df[["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]]
y = df["Rating"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]
        )
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("Mean Squared Error:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

sample = pd.DataFrame({
    "Genre": ["Action"],
    "Director": ["Rohit"],
    "Actor 1": ["ActorA"],
    "Actor 2": ["ActorC"],
    "Actor 3": ["ActorD"]
})

print("Predicted Rating:", model.predict(sample)[0])