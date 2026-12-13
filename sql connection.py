import os
import pandas as pd
import pyodbc
import urllib
from sqlalchemy import create_engine, text, types

# 1. Create SQL Server connection
connection_string = urllib.parse.quote_plus(
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=.\\SQLEXPRESS;"
    "DATABASE=DisasterTweetDB;"
    "Trusted_Connection=yes;"
    "TrustServerCertificate=yes;"
)

engine = create_engine(
    f"mssql+pyodbc:///?odbc_connect={connection_string}"
)

# 2. Load dataset
csv_path = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "disaster_tweets_preprocessed.csv"
)

data = pd.read_csv(csv_path)

print("Dataset loaded:", data.shape)

# 3. Insert into SQL Server
data.to_sql(
    name="disaster_tweets",
    con=engine,
    if_exists="replace",
    index=False,
    dtype={
        "keyword": types.NVARCHAR(255),
        "location": types.NVARCHAR(255),
        "text": types.NVARCHAR(2000),
        "clean_text": types.NVARCHAR(2000),
        "sentiment": types.NVARCHAR(50)
    }
)

print("Dataset successfully inserted into SQL Server!")

# 4. Verify insertion
with engine.connect() as connection:
    result = connection.execute(
        text("SELECT COUNT(*) FROM disaster_tweets")
    )
    print("Records inserted:", result.scalar())