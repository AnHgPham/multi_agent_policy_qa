"""
Local LLM Wrapper for Multi-Agent Policy QA System
Uses HuggingFace Transformers for local inference

Supports:
- Text generation with T5/mT5/ViT5 models
- Classification with BERT/PhoBERT models
- Automatic device selection (CPU/CUDA)
- FP16 inference for faster performance
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
    Pipeline
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load_hf_model(
    model_name: str,
    model_type: str,
    torch_dtype: torch.dtype,
    device: str
) -> tuple[Any, Any]:
    """Load and cache HF model/tokenizer to avoid repeated expensive loads."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    if model_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )

    model = model.to(device)
    model.eval()
    return tokenizer, model


@dataclass
class LLMConfig:
    """Configuration for local LLM."""
    model_name: str = "google/flan-t5-small"
    device: str = "auto"
    use_fp16: bool = True
    max_length: int = 512
    max_new_tokens: int = 256
    temperature: float = 0.1
    do_sample: bool = False
    num_beams: int = 1


class LocalLLM:
    """
    Local LLM wrapper using HuggingFace Transformers.
    
    Supports multiple model architectures:
    - Seq2Seq models (T5, mT5, ViT5) for question answering
    - Causal LM models (GPT-2, Bloom) for text generation
    
    Example:
        llm = LocalLLM(model_name="google/flan-t5-small")
        response = llm.generate("Summarize: This is a test document...")
    """
    
    # Model type detection based on model name patterns
    SEQ2SEQ_PATTERNS = ["t5", "mt5", "vit5", "bart", "mbart", "pegasus"]
    CAUSAL_PATTERNS = ["gpt", "bloom", "llama", "falcon", "mistral", "qwen"]
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        device: str = "auto",
        use_fp16: bool = True,
        max_length: int = 512,
        temperature: float = 0.1
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.temperature = temperature
        
        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # FP16 only on CUDA
        self.use_fp16 = use_fp16 and self.device == "cuda"
        self.torch_dtype = torch.float16 if self.use_fp16 else torch.float32
        
        # Detect model type
        self.model_type = self._detect_model_type()
        
        # Load model and tokenizer
        self._load_model()
        
        logger.info(
            f"[LocalLLM] Initialized {model_name} on {self.device} "
            f"(dtype={self.torch_dtype}, type={self.model_type})"
        )
    
    def _detect_model_type(self) -> Literal["seq2seq", "causal"]:
        """Detect model type based on model name."""
        model_lower = self.model_name.lower()
        
        for pattern in self.SEQ2SEQ_PATTERNS:
            if pattern in model_lower:
                return "seq2seq"
        
        for pattern in self.CAUSAL_PATTERNS:
            if pattern in model_lower:
                return "causal"
        
        # Default to seq2seq for unknown models
        return "seq2seq"
    
    def _load_model(self) -> None:
        """Load model and tokenizer from HuggingFace."""
        try:
            self.tokenizer, self.model = _load_hf_model(
                self.model_name,
                self.model_type,
                self.torch_dtype,
                self.device
            )
            
        except Exception as e:
            logger.error(f"Failed to load model '{self.model_name}': {e}")
            raise RuntimeError(f"Could not load model: {e}") from e
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float | None = None,
        do_sample: bool = False,
        num_beams: int = 1,
        **kwargs: Any
    ) -> str:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input text/prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (None uses default)
            do_sample: Whether to use sampling
            num_beams: Number of beams for beam search
            **kwargs: Additional generation arguments
            
        Returns:
            Generated text string
        """
        temp = temperature if temperature is not None else self.temperature
        
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temp if do_sample else None,
                do_sample=do_sample,
                num_beams=num_beams,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **kwargs
            )
        
        # Decode output
        if self.model_type == "seq2seq":
            # For seq2seq, output is the full generated sequence
            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        else:
            # For causal LM, need to remove the input tokens
            input_length = inputs["input_ids"].shape[1]
            generated = self.tokenizer.decode(
                outputs[0][input_length:],
                skip_special_tokens=True
            )
        
        return generated.strip()
    
    def invoke(self, messages: list[dict[str, str]]) -> "LLMResponse":
        """
        LangChain-compatible invoke method.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            
        Returns:
            LLMResponse object with 'content' attribute
        """
        # Convert messages to prompt
        prompt = self._messages_to_prompt(messages)
        
        # Generate response
        content = self.generate(prompt)
        
        return LLMResponse(content=content)
    
    def _messages_to_prompt(self, messages: list[dict[str, str]]) -> str:
        """Convert chat messages to a single prompt string."""
        parts = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "human" or role == "user":
                parts.append(f"Question: {content}")
            elif role == "assistant":
                parts.append(f"Answer: {content}")
            else:
                parts.append(content)
        
        return "\n\n".join(parts)
    
    def __repr__(self) -> str:
        return (
            f"LocalLLM(model={self.model_name!r}, "
            f"device={self.device!r}, type={self.model_type!r})"
        )


@dataclass
class LLMResponse:
    """Response object mimicking LangChain's response format."""
    content: str
    
    def __str__(self) -> str:
        return self.content


class LocalChatLLM(LocalLLM):
    """
    Chat-oriented wrapper for local LLM.
    Provides interface compatible with LangChain's ChatOpenAI.
    """
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        temperature: float = 0.1,
        max_tokens: int = 512,
        device: str = "auto",
        **kwargs: Any
    ) -> None:
        super().__init__(
            model_name=model_name,
            device=device,
            temperature=temperature,
            max_length=max_tokens,
            **kwargs
        )
        self.max_tokens = max_tokens
    
    def invoke(self, messages: Any) -> LLMResponse:
        """
        Invoke the model with messages.
        Compatible with LangChain's message format.
        """
        # Handle LangChain message objects
        if hasattr(messages, "__iter__") and not isinstance(messages, str):
            formatted_messages = []
            for msg in messages:
                if hasattr(msg, "content"):
                    # LangChain message object
                    role = getattr(msg, "type", "user")
                    formatted_messages.append({
                        "role": role,
                        "content": msg.content
                    })
                elif isinstance(msg, dict):
                    formatted_messages.append(msg)
                elif isinstance(msg, tuple):
                    # Tuple format: (role, content)
                    formatted_messages.append({
                        "role": msg[0],
                        "content": msg[1]
                    })
            messages = formatted_messages
        
        return super().invoke(messages)


@lru_cache(maxsize=4)
def get_local_llm(
    model_name: str = "google/flan-t5-small",
    device: str = "auto"
) -> LocalChatLLM:
    """
    Get cached LocalChatLLM instance.
    Uses LRU cache to avoid reloading models.
    
    Args:
        model_name: HuggingFace model name
        device: Device to use
        
    Returns:
        Cached LocalChatLLM instance
    """
    return LocalChatLLM(model_name=model_name, device=device)


# Alias for backward compatibility
ChatLocalLLM = LocalChatLLM
