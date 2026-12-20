import glob, os
import pandas as pd

UP = r"C:\Users\dhwan\OneDrive\Documents\college\SEM 5\ML\PROJECT\AADA-DATABase"
OUT = r"C:\Users\dhwan\OneDrive\Documents\college\SEM 5\ML\PROJECT\AADA-DATABase"

KEEP = ["Category", "Certainty", "Integrity",
        "Length (mm)", "Width (mm)", "Thickness (mm)",
        "Fragment length (mm)", "Fragment width (mm)", "Fragment thickness (mm)",
        "X", "Y", "z", "Municipality", "Site id"]
NUM = ["Certainty", "Length (mm)", "Width (mm)", "Thickness (mm)",
       "Fragment length (mm)", "Fragment width (mm)", "Fragment thickness (mm)",
       "X", "Y", "z"]

def load_age(files, age):
    frames = []
    for path in files:
        df = pd.read_csv(path, sep=";", encoding="utf-8", decimal=",", low_memory=False)
        df = df.rename(columns={"Length": "Length (mm)"})        # BA_bone_artefacts typo
        df = df.drop_duplicates()                                # exact duplicate rows
        df = df[[c for c in KEEP if c in df.columns]].copy()
        df["age"] = age
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out

sa = [f for f in glob.glob(f"{UP}/AADA Stone Age/*.csv") if "amber" not in os.path.basename(f).lower()]
ba = glob.glob(f"{UP}/AADA Bronze Age/*.csv")
ia = glob.glob(f"{UP}/AADA Iron Age/*.csv")

df = pd.concat([load_age(sa, "Stone Age"),
                load_age(ba, "Bronze Age"),
                load_age(ia, "Iron Age")], ignore_index=True)

# decimal commas: some files hold stray text such as '#NUM!', which makes pandas keep the whole
# column as strings, so convert comma -> dot by hand before coercing
for c in NUM:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
df["Certainty"] = df["Certainty"].where(df["Certainty"].between(1, 3))
df["Integrity"] = df["Integrity"].map({True: 1, False: 0, "True": 1, "False": 0, "TRUE": 1, "FALSE": 0})

# harmonise material labels (IA uses singular, SA/BA plural -> would leak the age)
df["Category"] = (df["Category"].str.strip().str.lower()
                  .str.replace("artefacts", "artefact", regex=False))
df = df.rename(columns={"Site id": "site_id", "Category": "material"})
df["site_id"] = df["site_id"].astype(str)

df.to_csv(f"{OUT}/aada_unified.csv", index=False)
print(df.shape)
print(df["age"].value_counts())