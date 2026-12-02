from dotenv import load_dotenv
import os

load_dotenv()


class Config:
    ENVIRONMENT = os.getenv("ENVIRONMENT", "dev")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    APP_NAME = os.getenv("APP_NAME", "QuizzAI")

    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8080))

    MAX_PDF_SIZE = int(os.getenv("MAX_PDF_SIZE", 10 * 1024 * 1024))  # 10MB default
    MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", 24000))

    @classmethod
    def is_dev(cls):
        return cls.ENVIRONMENT == "dev"

    @classmethod
    def validate(cls):
        print("=" * 50)
        print("🚀 QuizzAI Configuration")
        print("=" * 50)
        print(f"📦 App Name:      {cls.APP_NAME}")
        print(f"🌍 Environment:   {cls.ENVIRONMENT}")
        print(f"🏠 Host:          {cls.HOST}")
        print(f"🔌 Port:          {cls.PORT}")
        print(f"🤖 Groq Model:    {cls.GROQ_MODEL}")
        print(f"📄 Max PDF Size:  {cls.MAX_PDF_SIZE / (1024 * 1024):.1f} MB")
        print(f"🔑 Groq Key Set:  {'✅ Yes' if cls.GROQ_API_KEY else '❌ No (WILL FAIL!)'}")
        print("=" * 50)

        if not cls.GROQ_API_KEY:
            print("⚠️  WARNING: GROQ_API_KEY not set in .env file!")
            print("   Add GROQ_API_KEY=gsk_... to QuizzAi/Backend/.env")
            print("=" * 50)

    @classmethod
    def get_cors_origins(cls):
        if cls.is_dev():
            return ["*"]
        return [
            "http://localhost:3000",
            "http://localhost:5500",
            "http://localhost:5501",
            "http://127.0.0.1:5500",
            "http://127.0.0.1:5501",
        ]
