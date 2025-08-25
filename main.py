from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import logging
import time
from typing import Optional

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="AI Blog Writer API",
    description="API for generating high-quality blog content",
    version="1.4.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://your-production-frontend.vercel.app"],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# Load model
model_name = "google/flan-t5-base"
logger.info(f"Loading text model {model_name}...")

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    model.eval()
    logger.info("Text model loaded successfully!")
except Exception as e:
    logger.error(f"Error loading text model: {str(e)}")
    raise e


# Request model
class GenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=300, description="Topic to generate content from")
    tone: Optional[str] = Field("professional", description="Writing tone: professional, casual, academic, creative")
    max_new_tokens: Optional[int] = Field(250, ge=50, le=500, description="Number of new tokens to generate")
    temperature: Optional[float] = Field(0.7, ge=0.1, le=1.5, description="Randomness in generation")
    num_return_sequences: Optional[int] = Field(1, ge=1, le=3, description="Number of sequences to generate")


# Tone-specific templates (improved to force length)
TONE_TEMPLATES = {
    "professional": "Write a detailed, professional, and informative blog introduction about {topic}. Make it at least 3 paragraphs long with clear insights.",
    "casual": "Write a friendly, conversational, and engaging blog introduction about {topic}. Make it at least 3 paragraphs long as if chatting with a friend.",
    "academic": "Write an academic-style blog introduction about {topic}. Make it at least 3 paragraphs long with formal tone and structured reasoning.",
    "creative": "Write a creative and imaginative blog introduction about {topic}. Use storytelling and make it at least 3 paragraphs long."
}


@app.get("/")
async def health_check():
    return {"status": "healthy", "model": model_name, "device": str(device)}


@app.post("/generate")
async def generate_text(request: GenerationRequest):
    start_time = time.time()
    try:
        template = TONE_TEMPLATES.get(request.tone, TONE_TEMPLATES["professional"])
        formatted_prompt = template.format(topic=request.prompt)

        logger.info(f"Generating with tone={request.tone}, prompt={formatted_prompt[:60]}...")

        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                min_length=120,   # ✅ enforce longer outputs
                temperature=request.temperature,
                num_return_sequences=request.num_return_sequences,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.2,  # ✅ avoid loops
                early_stopping=True
            )

        generated_texts = [tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]

        processing_time = time.time() - start_time
        return {
            "generated_texts": generated_texts,
            "processing_time": f"{processing_time:.2f}s",
            "parameters": {
                "tone": request.tone,
                "temperature": request.temperature,
                "max_new_tokens": request.max_new_tokens
            }
        }

    except Exception as e:
        logger.error(f"Generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Text generation failed: {str(e)}")


@app.get("/model-info")
async def get_model_info():
    return {
        "model_name": model_name,
        "vocab_size": model.config.vocab_size,
        "architecture": model.config.architectures[0] if model.config.architectures else "Unknown",
        "available_tones": list(TONE_TEMPLATES.keys())
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
