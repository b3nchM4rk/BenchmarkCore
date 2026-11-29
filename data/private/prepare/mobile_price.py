
def prepare(df):
    return df.drop(columns="price_range").to_numpy(), df["price_range"].to_numpy()
