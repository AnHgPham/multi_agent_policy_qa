"""
Configuration file for Multi-Agent Policy QA System
Using Pydantic Settings for type-safe configuration management
"""
from pathlib import Path
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation and type safety."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Model Configuration (Local HuggingFace Models)
    model_name: str = Field(
        default="google/flan-t5-small",
        description="Local LLM model name from HuggingFace (must be Seq2Seq)"
    )
    generator_model: str = Field(
        default="google/flan-t5-small",
        description="Text generation model for Q&A"
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence embedding model"
    )
    
    # Device Configuration
    device: str = Field(
        default="auto",
        description="Device for inference: 'auto', 'cuda', 'cpu'"
    )
    use_fp16: bool = Field(
        default=True,
        description="Use FP16 for faster inference (requires GPU)"
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="LLM temperature for response generation"
    )
    
    # Agent Configuration
    max_iterations: int = Field(default=10, ge=1, le=100)
    max_tool_calls: int = Field(default=5, ge=1, le=50)
    timeout_seconds: int = Field(default=30, ge=5, le=300)
    
    # Retrieval Configuration
    vector_db_path: Path = Field(default=Path("./data/vector_db"))
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=200, ge=0, le=500)
    top_k_retrieval: int = Field(default=5, ge=1, le=20)
    
    # Verification Configuration
    min_confidence_score: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum confidence to accept answer"
    )
    citation_required: bool = Field(
        default=True,
        description="Require citations for all answers"
    )
    max_verification_attempts: int = Field(default=3, ge=1, le=10)
    
    # Paths
    data_dir: Path = Field(default=Path("./data"))
    policy_docs_dir: Path = Field(default=Path("./data/policy_documents"))
    test_questions_path: Path = Field(default=Path("./data/test_questions.json"))
    results_dir: Path = Field(default=Path("./results"))
    logs_dir: Path = Field(default=Path("./logs"))
    
    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, v: int, info) -> int:
        """Ensure chunk_overlap is less than chunk_size."""
        # Note: In Pydantic v2, we can't easily access other fields in validator
        # This is a basic validation
        if v >= 1000:  # Default chunk_size
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v
    
    def create_directories(self) -> None:
        """Create all necessary directories."""
        for path in [
            self.data_dir,
            self.policy_docs_dir,
            self.results_dir,
            self.logs_dir,
            self.vector_db_path
        ]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance (singleton pattern)."""
    settings = Settings()
    settings.create_directories()
    return settings


# Create settings instance and export commonly used values
# This maintains backward compatibility with existing code
_settings = get_settings()

# Model Configuration
MODEL_NAME = _settings.model_name
EMBEDDING_MODEL = _settings.embedding_model
TEMPERATURE = _settings.temperature

# Agent Configuration
MAX_ITERATIONS = _settings.max_iterations
MAX_TOOL_CALLS = _settings.max_tool_calls
TIMEOUT_SECONDS = _settings.timeout_seconds

# Retrieval Configuration
VECTOR_DB_PATH = str(_settings.vector_db_path)
CHUNK_SIZE = _settings.chunk_size
CHUNK_OVERLAP = _settings.chunk_overlap
TOP_K_RETRIEVAL = _settings.top_k_retrieval

# Verification Configuration
MIN_CONFIDENCE_SCORE = _settings.min_confidence_score
CITATION_REQUIRED = _settings.citation_required
MAX_VERIFICATION_ATTEMPTS = _settings.max_verification_attempts

# Paths
DATA_DIR = str(_settings.data_dir)
POLICY_DOCS_DIR = str(_settings.policy_docs_dir)
TEST_QUESTIONS_PATH = str(_settings.test_questions_path)
RESULTS_DIR = str(_settings.results_dir)
LOGS_DIR = str(_settings.logs_dir)
