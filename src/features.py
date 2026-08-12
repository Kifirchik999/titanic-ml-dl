import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the engineered Titanic features used in the experiments."""
    result = df.copy()
    result["FamilySize"] = result["SibSp"] + result["Parch"] + 1
    result["IsAlone"] = (result["FamilySize"] == 1).astype(int)

    result["Title"] = (
        result["Name"]
        .str.extract(r",\s*([^.]*)\.", expand=False)
        .str.strip()
    )
    common_titles = ["Mr", "Mrs", "Miss", "Master"]
    result.loc[~result["Title"].isin(common_titles), "Title"] = "Rare"

    result["CabinKnown"] = result["Cabin"].notna().astype(int)
    result["FarePerPerson"] = result["Fare"] / result["FamilySize"]
    return result
