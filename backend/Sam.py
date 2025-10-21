from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os
from datetime import datetime, timedelta
import uuid
import google.generativeai as genai
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import ConnectionFailure, OperationFailure
import time
import logging
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Health Chatbot API - Embedded Schema",
    description="Full implementation of MongoDB schema with embedded messages for a single document per conversation.",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Environment variables
MONGO_URI = os.getenv("MONGO_URI")
GENAI_API_KEY = os.getenv("GENAI_API_KEY")

# Validate environment variables
if not MONGO_URI:
    raise ValueError("MONGO_URI environment variable is required")
if not GENAI_API_KEY:
    raise ValueError("GENAI_API_KEY environment variable is required")

# MongoDB connection with enhanced error handling
try:
    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=10000,
        socketTimeoutMS=30000
    )
    # Test connection
    client.admin.command('ping')
    db = client.get_database()
    
    # Initialize collection (ONLY one collection now)
    conversations_collection = db["conversations"]
    
    # Create indexes for performance on the main collection
    # Note: Messages will be queried via the conversation_id and within the document itself.
    conversations_collection.create_index([("conversation_id", ASCENDING)], unique=True)
    conversations_collection.create_index([("created_at", DESCENDING)])
    conversations_collection.create_index([("last_activity_at", DESCENDING)])
    conversations_collection.create_index([("is_active", ASCENDING)])
    
    logger.info("MongoDB connected successfully with embedded schema indexes")
    
except Exception as e:
    logger.error(f"MongoDB connection failed: {e}")
    raise

# Configure Gemini
try:
    genai.configure(api_key=GENAI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-flash")
    logger.info("Gemini API configured successfully")
except Exception as e:
    logger.error(f"Gemini API configuration failed: {e}")
    raise

# Pydantic Models for the Embedded Schema
class Message(BaseModel):
    role: str
    content: str
    timestamp: datetime
    # Adding message_id to reflect the structure, even if it's generated client-side or on insertion
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4())) 

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=450, description="User message")
    conversation_id: Optional[str] = Field(None, description="Existing conversation ID")
    metadata: Optional[Dict[str, Any]] = Field(None, description="User metadata")

class ChatResponse(BaseModel):
    reply: str
    conversation_id: str
    # message_id will now be the unique ID of the assistant's message in the embedded array
    message_id: str
    timestamp: datetime

class ConversationResponse(BaseModel):
    conversation_id: str
    messages: List[Message]
    created_at: datetime
    last_activity_at: datetime
    message_count: int
    is_active: bool
    metadata: Dict[str, Any]

class ConversationListResponse(BaseModel):
    conversations: List[Dict[str, Any]]
    total: int
    skip: int
    limit: int

class ErrorResponse(BaseModel):
    error: str
    detail: str
    conversation_id: Optional[str] = None
    timestamp: datetime

# Enhanced prompt generator with context awareness (NO CHANGE)
def generate_health_prompt(user_message: str, context_text: str) -> str:
    user_message_lower = user_message.lower().strip()
    
    # Greeting detection - keep it simple and human
    greeting_keywords = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "howdy"]
    is_greeting = any(greeting in user_message_lower for greeting in greeting_keywords)
    
    if is_greeting:
        return """You are a friendly health assistant. Keep responses warm and brief.

Respond like a human having a casual conversation. No medical information in greetings.

Assistant:"""

    # Thanks detection
    thanks_keywords = ["thanks", "thank you", "thankyou", "appreciate", "thx"]
    is_thanks = any(thanks in user_message_lower for thanks in thanks_keywords)
    
    if is_thanks:
        return """You are a friendly health assistant. Respond warmly and briefly.

Assistant:"""

    # Improved irrelevant topics detection - more comprehensive
    irrelevant_keywords = [
        # People
        "elon musk", "musk", "trump", "biden", "celebrity", "actor", "actress", "singer",
        # Business/Tech
        "tesla", "spacex", "twitter", "business", "company", "startup", "technology",
        "programming", "coding", "software", "computer", "phone", "ai", "artificial intelligence",
        # Entertainment
        "sports", "movie", "film", "music", "game", "gaming", "entertainment", 
        # Finance
        "stock", "crypto", "bitcoin", "investment", "finance", "money", "economy",
        # Other
        "weather", "travel", "vacation", "shopping", "fashion", "cars", "vehicle",
        "politics", "government", "election", "relationship", "dating", "marriage",
        "cooking", "recipe", "restaurant", "food review", "marketing"
    ]
    
    # Check for irrelevant topics
    is_irrelevant = any(keyword in user_message_lower for keyword in irrelevant_keywords)
    
    if is_irrelevant:
        return f"""You are a health assistant that only answers health-related questions.

The user asked: "{user_message}"

This is not a health topic. Politely decline to answer and redirect to health topics.

Keep it brief and friendly.

Assistant:"""

    # Check if it's a simple follow-up or continuation
    simple_followups = ["ok", "okay", "alright", "got it", "i see", "cool", "nice", "good", "great"]
    is_simple_followup = any(followup in user_message_lower for followup in simple_followups)
    
    if is_simple_followup:
        return """You are a friendly health assistant. Keep responses brief and engaging.

Acknowledge briefly and ask if they have health questions.

Assistant:"""

    # Main health prompt - concise and human-like
    return f"""You are a friendly health assistant. Have natural conversations while providing helpful health information.

IMPORTANT GUIDELINES:
- Be conversational and human-like
- Keep responses around 100-200 words maximum
- Include brief medical disclaimer naturally in conversation
- Never diagnose or prescribe
- Use simple, relatable language
- Show empathy and understanding
- If health question, gently ask for age if not mentioned
- Stay on health topics only

CONVERSATION HISTORY:
{context_text}

USER'S QUESTION:
{user_message}

Respond like you're chatting with a friend who needs health guidance:

Assistant:"""

# Background task for cleanup (MODIFIED)
async def cleanup_old_conversations():
    """Clean up conversations older than 30 days"""
    try:
        cutoff_date = datetime.utcnow() - timedelta(days=30)
        result = conversations_collection.update_many(
            {"last_activity_at": {"$lt": cutoff_date}, "is_active": True},
            {"$set": {"is_active": False, "archived_at": datetime.utcnow()}}
        )
        logger.info(f"🧹 Cleaned up {result.modified_count} old conversations")
    except Exception as e:
        logger.error(f"Cleanup error: {e}")

# API Endpoints (HEAVILY MODIFIED /chat and /get_conversation)
@app.post("/chat", response_model=ChatResponse, responses={
    503: {"model": ErrorResponse, "description": "Service unavailable"},
    500: {"model": ErrorResponse, "description": "Internal server error"}
})
async def chat_endpoint(request: ChatRequest, background_tasks: BackgroundTasks):
    start_time = time.time()
    
    # Validate message
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    conversation_id = request.conversation_id
    user_metadata = request.metadata or {}
    
    try:
        current_time = datetime.utcnow()
        
        # Define user message object
        user_message_id = str(uuid.uuid4())
        user_message_doc = {
            "role": "user",
            "content": request.message.strip(),
            "timestamp": current_time,
            "message_id": user_message_id 
        }

        # Create or update conversation
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
            conversation_doc = {
                "conversation_id": conversation_id,
                "created_at": current_time,
                "last_activity_at": current_time,
                "metadata": {
                    **user_metadata,
                    "user_agent": user_metadata.get("user_agent", "unknown"),
                    "platform": user_metadata.get("platform", "web"),
                    "tags": ["health_chat"],
                    "created_via": "embedded_implementation"
                },
                "messages": [user_message_doc], # Start with user message
                "message_count": 1,
                "is_active": True
            }
            conversations_collection.insert_one(conversation_doc)
            logger.info(f"🆕 New conversation (embedded): {conversation_id}")
            context_messages = [user_message_doc]
        else:
            # Find and update the existing conversation
            # We use $push to append the new user message
            update_result = conversations_collection.find_one_and_update(
                {"conversation_id": conversation_id},
                {
                    "$push": {"messages": user_message_doc},
                    "$set": {
                        "last_activity_at": current_time,
                        "metadata.user_agent": user_metadata.get("user_agent", "unknown"),
                        "metadata.last_question": request.message[:100]
                    },
                    "$inc": {"message_count": 1}
                },
                return_document=True # Return the updated document
            )

            if not update_result:
                raise HTTPException(status_code=404, detail=f"Conversation {conversation_id} not found.")

            # Get conversation context (last 10 messages from the embedded array)
            # MongoDB's $slice operator can be used for efficiency if only context is needed,
            # but for simplicity and consistency with the previous context-gathering logic,
            # we'll use the full document here, which is fine for small conversations.
            # NOTE: For very long conversations (1000s of messages), a different approach 
            # (or the two-collection model) would be more performant.
            all_messages = update_result.get("messages", [])
            context_messages = all_messages[-10:]

        # Format context for Gemini
        context_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in context_messages])

        # Generate AI response
        assistant_reply = "I apologize, but I'm having trouble processing your request. Please try again."
        try:
            prompt = generate_health_prompt(request.message, context_text)
            response = model.generate_content(prompt)
            assistant_reply = response.text
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            # If API fails, store a system message
            assistant_reply_doc = {
                "role": "system",
                "content": f"API Error: {str(e)}",
                "timestamp": datetime.utcnow(),
                "message_id": str(uuid.uuid4()),
                "error_flag": True
            }

        # Store assistant response
        assistant_message_id = str(uuid.uuid4())
        if 'error_flag' not in locals().get('assistant_reply_doc', {}):
            assistant_reply_doc = {
                "role": "assistant",
                "content": assistant_reply,
                "timestamp": datetime.utcnow(),
                "message_id": assistant_message_id
            }

        # Push the assistant's message and update metadata
        conversations_collection.update_one(
            {"conversation_id": conversation_id},
            {
                "$push": {"messages": assistant_reply_doc},
                "$set": {"last_activity_at": datetime.utcnow()},
                "$inc": {"message_count": 1} # Increment count for the assistant's message
            }
        )

        response_time = time.time() - start_time
        logger.info(f"Chat completed (embedded): {conversation_id} | Time: {response_time:.2f}s")

        background_tasks.add_task(cleanup_old_conversations)

        return ChatResponse(
            reply=assistant_reply,
            conversation_id=conversation_id,
            message_id=assistant_message_id,
            timestamp=datetime.utcnow()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        # Return a 500 with the error response model for consistency
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(conversation_id: str):
    try:
        conversation = conversations_collection.find_one({"conversation_id": conversation_id})
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        # Convert the embedded list of dicts to a list of Pydantic Message models
        messages_pydantic = [
            Message(
                role=msg["role"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                message_id=msg.get("message_id", str(uuid.uuid4()))
            )
            for msg in conversation.get("messages", [])
        ]

        return ConversationResponse(
            conversation_id=conversation_id,
            messages=messages_pydantic,
            created_at=conversation["created_at"],
            last_activity_at=conversation["last_activity_at"],
            message_count=conversation.get("message_count", len(messages_pydantic)),
            is_active=conversation["is_active"],
            metadata=conversation.get("metadata", {})
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get conversation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    try:
        # Only need to delete one document from the conversations collection
        conv_result = conversations_collection.delete_one({"conversation_id": conversation_id})

        if conv_result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Conversation not found")

        logger.info(f"🗑️ Deleted conversation (embedded): {conversation_id}")

        return {
            "message": f"Deleted {conv_result.deleted_count} conversation document",
            "conversation_id": conversation_id
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete conversation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations", response_model=ConversationListResponse)
async def list_conversations(
    active_only: bool = True,
    skip: int = 0,
    limit: int = 20
):
    try:
        query = {"is_active": True} if active_only else {}
        
        # Projection to exclude the potentially large 'messages' array for list view performance
        conversations = list(conversations_collection.find(query, {"messages": 0})
            .sort("last_activity_at", -1)
            .skip(skip)
            .limit(limit))
        
        for conv in conversations:
            conv["_id"] = str(conv["_id"])
            
        total = conversations_collection.count_documents(query)

        return ConversationListResponse(
            conversations=conversations,
            total=total,
            skip=skip,
            limit=limit
        )

    except Exception as e:
        logger.error(f"List conversations error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/conversations/{conversation_id}/archive")
async def archive_conversation(conversation_id: str):
    try:
        result = conversations_collection.update_one(
            {"conversation_id": conversation_id},
            {"$set": {"is_active": False, "archived_at": datetime.utcnow()}}
        )
        
        if result.modified_count == 0:
            raise HTTPException(status_code=404, detail="Conversation not found")
            
        return {"message": f"Conversation {conversation_id} archived"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Archive conversation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    try:
        client.admin.command('ping')
        model.generate_content("health check")
        
        conv_count = conversations_collection.count_documents({})
        active_conv = conversations_collection.count_documents({"is_active": True})
        
        # Cannot get a simple "message count" without iterating, so we use a proxy or omit
        
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow(),
            "database": {
                "connected": True,
                "conversations": conv_count,
                "active_conversations": active_conv,
                "schema": "Embedded Messages"
            },
            "gemini": {"configured": True}
        }
        
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")

@app.get("/")
async def root():
    return {
        "message": "Health Chatbot API is running",
        "version": "2.0.0 (Embedded Schema)",
        "status": "active",
        "features": [
            "MongoDB embedded schema implementation",
            "Conversation session management", 
            "Metadata tracking",
            "Error handling",
            "Performance indexes on conversation metadata",
            "Background cleanup tasks"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Starting Complete Health Chatbot API (Embedded Schema)...")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")