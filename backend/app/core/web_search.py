import logging
from typing import List, Dict, Any, Tuple, Optional

from app.config import settings

logger = logging.getLogger(__name__)

CLINICAL_TRIGGER_KEYWORDS = [
    "guideline",
    "treatment goal",
    "recommendation",
    "standard for",
    "what should",
    "management of",
    "protocol",
    "therapy options",
    "contraindication"
]

TRUSTED_MEDICAL_DOMAINS = [
    "ncbi.nlm.nih.gov",
    "mayoclinic.org",
    "healthline.com",
    "who.int",
    "cdc.gov",
    "medlineplus.gov"
]


class MedicalWebSearchAgent:
    """Handles agentic clinical web search fallback when local context is insufficient."""

    def __init__(self):
        self.client: Optional[Any] = None
        self.is_ready: bool = False

    def initialize(self):
        """Initializes Tavily client if API key is provided."""
        if settings.TAVILY_API_KEY:
            try:
                from tavily import TavilyClient
                self.client = TavilyClient(api_key=settings.TAVILY_API_KEY)
                self.is_ready = True
                logger.info("Tavily Medical Web Search Agent initialized successfully.")
            except ImportError:
                logger.warning("tavily-python package not installed. External search fallback will be disabled.")
                self.client = None
                self.is_ready = False
            except Exception as e:
                logger.warning(f"Failed to initialize TavilyClient: {e}")
                self.client = None
                self.is_ready = False
        else:
            logger.info("TAVILY_API_KEY not configured. External web fallback disabled.")
            self.client = None
            self.is_ready = False

    def should_trigger(self, query: str, context: str) -> bool:
        """Determines if external medical web search should be executed."""
        if not self.is_ready or not self.client:
            return False
            
        q_lower = query.lower()
        has_thin_context = len(context.strip()) < 150
        has_guideline_intent = any(keyword in q_lower for keyword in CLINICAL_TRIGGER_KEYWORDS)
        
        return has_thin_context or has_guideline_intent

    def search_clinical_guidelines(
        self,
        query: str,
        max_results: int = 3
    ) -> Tuple[List[Dict[str, str]], str]:
        """Executes a search scoped to trusted clinical databases and returns web sources & formatted context."""
        if not self.is_ready or not self.client:
            return [], ""

        try:
            logger.info(f"Triggering Tavily Medical Search Agent for query: {query!r}")
            tavily_response = self.client.search(
                query=f"medical clinical guidelines {query}",
                search_depth="basic",
                max_results=max_results,
                include_domains=TRUSTED_MEDICAL_DOMAINS
            )

            web_results = tavily_response.get("results", [])
            web_sources: List[Dict[str, str]] = []
            web_context_blocks: List[str] = []

            for res in web_results:
                title = res.get("title", "Medical Guideline")
                url = res.get("url", "")
                content = res.get("content", "")
                
                web_sources.append({"source": title, "url": url})
                web_context_blocks.append(f"Web Source [{title}] ({url}):\n{content}")

            if web_context_blocks:
                augmented_context = "\n\n--- EXTERNAL WEB CLINICAL GUIDELINES ---\n" + "\n\n".join(web_context_blocks)
                return web_sources, augmented_context
                
            return [], ""

        except Exception as e:
            logger.error(f"Tavily search execution failed: {e}")
            return [], ""


# Global web search instance
web_agent = MedicalWebSearchAgent()
