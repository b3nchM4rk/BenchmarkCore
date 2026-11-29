
def prepare(df):
    X = df.drop(columns=["StudentID", "GPA", "GradeClass"])
    return X.to_numpy(), df["GradeClass"].to_numpy()
