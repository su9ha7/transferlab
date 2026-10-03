import pandas as pd

INPUT = "data/processed/sofascore_transfermarkt_gk_mapping.csv"
OUTPUT = "data/processed/sofascore_transfermarkt_gk_mapping_validated.csv"

df = pd.read_csv(INPUT)

# Manually verified cross-provider mappings
verified = {
    15479: 29692,      # Lukasz Fabianski
    50539: 71271,      # Adrian San Miguel
    852412: 453704,    # Alvaro Fernandez
    882604: 465555,    # Djordje Petrovic
    1005959: 488935,   # Hakon Valdimarsson
    1128801: 829299,   # Max Weiss
}

reasons = {
    15479: "Verified Transfermarkt player ID",
    50539: "Cross-provider ID verification",
    852412: "Name/club/season verification",
    882604: "Cross-provider player verification",
    1005959: "Cross-provider ID verification",
    1128801: "Name/club/season verification",
}

for sofa_id, tm_id in verified.items():

    mask = df["sofascore_player_id"] == sofa_id

    df.loc[mask, "transfermarkt_player_id"] = tm_id
    df.loc[mask, "match_status"] = "CONFIRMED_MANUAL"
    df.loc[mask, "match_reason"] = reasons[sofa_id]
    df.loc[mask, "match_score"] = 100


# Anything still unresolved stays unresolved.
df.to_csv(OUTPUT, index=False)

print("===================================")
print("VALIDATED MAPPING CREATED")
print("===================================")

print("\nStatus counts:")
print(df["match_status"].value_counts())

print("\nUnresolved:")
print(
    df[
        ~df["match_status"].isin(
            ["NAME_EXACT", "CONFIRMED_MANUAL"]
        )
    ].to_string(index=False)
)

print("\nSaved:")
print(OUTPUT)