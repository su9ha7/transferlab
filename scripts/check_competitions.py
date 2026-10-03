import duckdb

DB = r"C:\Users\SAI SUDHISH\Desktop\transferlab\data\raw\transfermarket\transfermarkt-datasets.duckdb"

con = duckdb.connect(DB, read_only=True)

query = """
SELECT
    competition_id,
    competition_type,
    COUNT(*) AS games
FROM games
WHERE competition_id IN (
    'CL',
    'CLQ',
    'EL',
    'ELQ',
    'ECL',
    'ECLQ'
)
GROUP BY
    competition_id,
    competition_type
ORDER BY
    competition_id
"""

result = con.execute(query).fetchdf()

print(result.to_string(index=False))

con.close()