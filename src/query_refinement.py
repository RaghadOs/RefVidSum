"""Query refinement using Gemini API."""

import os
import google.generativeai as genai


class QueryRefiner:
    """Gemini-based query refinement for video summarization and image generation."""
    
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        """Initialize Gemini API.
        
        Args:
            model_name: Name of the Gemini model to use
            
        Raises:
            RuntimeError: If GEMINI_API_KEY environment variable is not set
        """
        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        if not gemini_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Please set it as an environment variable:\\n"
                "  export GEMINI_API_KEY=your_api_key"
            )
        
        genai.configure(api_key=gemini_key)
        self._gemini = genai.GenerativeModel(model_name)
    
    def refine_query_gemini(self, user_query: str) -> str:
        """Refine user query for video summarization.
        
        Args:
            user_query: Original user query
            
        Returns:
            Refined query starting with "Summarize the video…"
        """
        prompt = (
            "You are a helpful assistant for query-focused video summarization.\\n"
            "Transform the short user query into a vivid, step-by-step visual description.\\n"
            "Focus ONLY on observable audio-visual elements: people, actions, tools, setting, scene transitions.\\n"
            "Be concrete and visual.\\n\\n"
            f"User query:\\n{user_query}\\n\\n"
            "Summarize the video…"
        )
        resp = self._gemini.generate_content(prompt)
        text = (getattr(resp, "text", "") or "").strip()
        if not text.lower().startswith("summarize the video"):
            text = "Summarize the video… " + text
        return text
    
    def refine_image_prompt_gemini(self, user_query: str, max_len: int = 180) -> str:
        """Refine user query for image generation (Stable Diffusion).
        
        Args:
            user_query: Original user query
            max_len: Maximum length of refined prompt
            
        Returns:
            Refined prompt starting with "Generate image of"
        """
        prompt = (
            "You are an expert prompt engineer for an image generation model.\\n"
            "Rewrite the user's query into a concise visual prompt that clearly specifies:\\n"
            "- subjects (who/what), actions, setting/location, style, lighting, and perspective.\\n"
            "- Avoid opinions, emotions, or storytelling. No camera brands. No extra instructions.\\n"
            "The rewritten prompt MUST begin with: 'Generate image of ' (exact words).\\n\\n"
            f"User query:\\n{user_query}\\n\\n"
            "Refined image prompt:"
        )
        resp = self._gemini.generate_content(prompt)
        text = (getattr(resp, "text", "") or "").strip()
        anchor = "generate image"
        i = text.lower().find(anchor)
        if i != -1:
            text = text[i:].strip()
        if not text.lower().startswith("generate image"):
            text = "Generate image of a clear scene, specify subjects, setting, style, lighting, perspective."
        if len(text) > max_len:
            text = text[:max_len].rstrip()
        return text
