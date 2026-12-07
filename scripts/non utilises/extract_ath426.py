from pathlib import Path
import pandas as pd

files = sorted(Path("candidate/data/timeseries").glob("R*.parquet"))
parts = []

for f in files:
    df = pd.read_parquet(f)
    athlete = df[df["athlete_id"] == "ATH426"]
    if not athlete.empty:
        parts.append(athlete)
        print(f"{f.name}: {len(athlete)} lignes")

result = pd.concat(parts, ignore_index=True)
result.to_parquet("ATH426_timeseries.parquet", index=False)

print("\nTotal :", len(result), "lignes")
print("Courses :", result["race_id"].nunique())
print("Taille :", Path("ATH426_timeseries.parquet").stat().st_size / 1e6, "Mo")