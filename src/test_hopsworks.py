
import os
import hopsworks
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("HOPSWORKS_API_KEY")

if not API_KEY:
    raise ValueError("HOPSWORKS_API_KEY not found in .env")

project = hopsworks.login(
    project="HAAL_E_MAUSAM",
    api_key_value=API_KEY,
    engine="python"
)

print("Successfully connected to Hopsworks!")
print("Project:", project.name)
