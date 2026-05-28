from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai
import os
from pydantic import BaseModel

app = FastAPI(title="Pro-Path AI", version="1.0.0")

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini API
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set")

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemini-pro")


class QueryRequest(BaseModel):
    prompt: str


class QueryResponse(BaseModel):
    response: str


@app.get("/")
def root():
    return {
        "message": "Pro-Path AI API",
        "version": "1.0.0",
        "status": "running"
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_gemini(request: QueryRequest):
    """Query Gemini with a prompt"""
    try:
        response = model.generate_content(request.prompt)
        return QueryResponse(response=response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
