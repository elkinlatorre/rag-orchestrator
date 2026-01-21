import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not Config.GROQ_API_KEY:
    raise ValueError("Key GROQ_API_KEY not found in .env")