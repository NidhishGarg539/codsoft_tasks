import pandas as pd
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = """PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked
1,0,3,John Smith,male,22,1,0,A12345,7.25,,S
2,1,1,Mary Brown,female,38,1,0,PC17599,71.28,C85,C
3,1,3,Anna Wilson,female,26,0,0,STON123,7.92,,S
4,1,1,Robert Taylor,male,35,1,0,113803,53.10,C123,S
5,0,3,James Johnson,male,35,0,0,373450,8.05,,S
6,0,3,David Lee,male,28,0,0,330877,8.46,,Q
7,1,2,Susan White,female,19,0,0,248706,13.00,,S
8,0,3,Michael Davis,male,30,0,0,349909,7.90,,S
9,1,1,Linda Harris,female,45,1,1,PC17601,83.47,C65,C
10,0,3,William Clark,male,20,0,0,347082,8.05,,S
"""

df = pd.read_csv(StringIO(data))

df["Age"] = SimpleImputer(strategy="median").fit_transform(df[["Age"]])
df["Fare"] = SimpleImputer(strategy="median").fit_transform(df[["Fare"]])
df["Embarked"] = SimpleImputer(strategy="most_frequent").fit_transform(df[["Embarked"]]).ravel()
df["Cabin"] = df["Cabin"].fillna("Unknown")

le = LabelEncoder()

df["Sex"] = le.fit_transform(df["Sex"])
df["Embarked"] = le.fit_transform(df["Embarked"])
df["Cabin"] = le.fit_transform(df["Cabin"])

X = df.drop(["PassengerId", "Name", "Ticket", "Survived"], axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance)