import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Setup the client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

try:
    # We switch to 'gemini-2.5-flash-lite' for the best Free Tier compatibility
    resp = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents="Say 'System Online' in one short sentence."
    )
    print("--- SUCCESS ---")
    print(resp.text)

except Exception as e:
    print(f"--- ERROR --- \n{e}")