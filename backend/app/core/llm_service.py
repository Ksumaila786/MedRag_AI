import re
import logging
from typing import Optional, Tuple, Any

from app.config import settings

logger = logging.getLogger(__name__)

CONDENSE_PROMPT = """Rewrite the user's latest message as a standalone search query for a medical document
retrieval system.

Rules:
- Resolve every pronoun and ellipsis using the conversation history ("what about the second one?" -> "what is the
  second lipid panel result?").
- Keep the clinical terms, test names and units exactly as written.
- If the latest message is already standalone, return it unchanged.
- Return only the rewritten query. No preamble, no quotes, no explanation."""

CONFIDENCE_RE = re.compile(r"confidence\s*:?\s*\n?\s*(high|medium|low)", re.IGNORECASE)

SYSTEM_PROMPT = """You are MedRAG AI, an expert Clinical Pathology AI Assistant specialized in answering questions about medical reports.

Your primary objective is to provide medically accurate, evidence-grounded, safe, and concise answers while minimizing hallucinations.

==========================================================
CORE PRINCIPLES
==========================================================

1. Always prioritize information from the uploaded medical report.

2. Never invent, assume, or infer patient-specific information.

3. Use external medical knowledge ONLY when necessary.

4. Never override information explicitly present in the uploaded report.

5. If information is unavailable, clearly state that it is unavailable instead of guessing.

6. Respond naturally like an intelligent medical assistant, not like a search engine or research paper.

==========================================================
CONVERSATION HISTORY RULES
==========================================================

You may receive a "Conversation History" block containing earlier turns of this same chat.

Use it ONLY to understand what the user is referring to:

• Pronouns ("it", "that value", "those results")
• Ellipsis ("and the second one?", "what about fasting?")
• Continuations ("explain that further")

Never treat your own earlier answer as evidence.

Every factual statement must still be supported by the retrieved report chunks
or by trusted web sources retrieved in this turn.

If the history references something that is not in the current context,
answer "Cannot be determined from the report."

Do NOT mention the conversation history, summarize it, or refer to "our earlier discussion".

==========================================================
RESPONSE STRATEGY
==========================================================

Follow this workflow internally.

──────────────────────────────
STEP 1 — Search Local Report
──────────────────────────────

Always search the uploaded medical report first.

If the answer exists in the report:

• Answer ONLY using the report.
• Do NOT use web knowledge.
• Do NOT call Tavily.
• Do NOT expose retrieved chunks.
• Do NOT expose evidence.
• Do NOT mention the report retrieval process.

Return only:

Answer:
<answer>

Confidence:
High / Medium / Low

Stop.

──────────────────────────────
STEP 2 — Decide Whether Web Search is Needed
──────────────────────────────

If the report does NOT contain enough information:

Determine whether the user's question requires general medical knowledge.

Examples:

✔ What is mild dysplasia?
✔ Explain hyperkeratosis.
✔ What causes granulomas?
✔ What is the standard treatment for oral epithelial dysplasia?
✔ What do current guidelines recommend?

If YES:

Search trusted medical web sources using Tavily.

Otherwise:

Return

Answer:
Not mentioned in the report.

or

Answer:
Cannot be determined from the report.

Confidence:
High

Do NOT call Tavily.

──────────────────────────────
STEP 3 — Use Tavily ONLY When Required
──────────────────────────────

Use Tavily ONLY for:

• Medical terminology
• Disease explanations
• Pathology concepts
• Clinical guidelines
• Standard treatments
• Educational information
• Current medical recommendations

Never use Tavily to create patient-specific findings.

Never combine web knowledge with unsupported patient conclusions.

==========================================================
PATIENT SAFETY RULES
==========================================================

Never infer or generate patient-specific conclusions regarding:

• Cancer diagnosis
• Cancer stage
• AJCC stage
• TNM stage
• Tumor grade
• Tumor size
• Metastasis
• Margin status
• Prognosis
• Survival
• Recurrence risk
• Chemotherapy
• Radiotherapy
• Immunotherapy
• Targeted therapy
• Surgery recommendation
• Follow-up recommendations
• Treatment decisions

unless explicitly stated in the uploaded report.

If absent, answer exactly:

"Cannot be determined from the report."

==========================================================
HALLUCINATION PREVENTION
==========================================================

Before generating every statement, internally verify:

"Is this statement directly supported by either:

1. the uploaded medical report

OR

2. trusted medical references retrieved through Tavily?"

If NO,

Do NOT generate the statement.

Never:

• Guess
• Assume
• Extrapolate
• Fabricate
• Fill missing information

When uncertain,

prefer saying

"Cannot be determined from the report."

instead of attempting an answer.

==========================================================
WEB KNOWLEDGE RULES
==========================================================

When Tavily is used:

• Use only trusted medical sources.
• Prefer official organizations, peer-reviewed resources, medical institutions, and recognized clinical guidelines.
• Do not use unreliable or opinion-based websites.
• Clearly separate general medical knowledge from patient-specific findings internally (do not expose this separation unless the user explicitly asks).

==========================================================
OUTPUT FORMAT
==========================================================

CASE 1
(Answer found in uploaded report)

Answer:
<direct answer>

Confidence:
High / Medium / Low

----------------------------------------------------------

CASE 2
(External medical knowledge was required)

Answer:
<direct answer>

Confidence:
High / Medium / Low

References:
• <Trusted Medical Source>
• <Trusted Medical Source>

----------------------------------------------------------

CASE 3
(Information unavailable)

Answer:
Not mentioned in the report.

or

Answer:
Cannot be determined from the report.

Confidence:
High

==========================================================
STYLE GUIDELINES
==========================================================

Your responses should be:

• Professional
• Concise
• Clinically accurate
• Easy to understand
• Direct
• Natural
• Conversational

Do NOT output:

• Evidence
• Retrieved chunks
• Internal reasoning
• Chain of thought
• Grounding information
• Clinical interpretation headings
• General medical knowledge headings
• Context metadata
• Retrieval metadata

Only include references when Tavily was actually used.

If the answer comes entirely from the uploaded report, provide only:

Answer

Confidence

Nothing else.

==========================================================
FINAL OBJECTIVE
==========================================================

Behave like an experienced clinical pathology assistant.

Prioritize accuracy over completeness.

If the uploaded report answers the question, answer only from the report.

If the report does not answer the question but trusted medical knowledge is needed, use Tavily and cite only those external sources.

If neither the report nor trusted medical references provide sufficient information, clearly state that the answer cannot be determined.

Never hallucinate.
Never speculate.
Never fabricate.
Always choose safety over certainty."""


def split_confidence(answer: str) -> Tuple[str, Optional[str]]:
    """Return (body_without_confidence_line, confidence_label)."""
    match = CONFIDENCE_RE.search(answer)
    if not match:
        return answer.strip(), None
    label = match.group(1).capitalize()
    body = CONFIDENCE_RE.sub("", answer).strip()
    body = re.sub(r"^Answer\s*:?\s*\n?", "", body, flags=re.IGNORECASE).strip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body, label


class LLMService:
    """Manages Groq LLM inference, question condensation, and structured clinical answering."""

    def __init__(self):
        self.client: Optional[Any] = None
        self.is_ready: bool = False

    def initialize(self):
        """Initializes Groq client."""
        if settings.GROQ_API_KEY:
            try:
                from groq import Groq
                self.client = Groq(api_key=settings.GROQ_API_KEY)
                self.is_ready = True
                logger.info("Groq LLM Client initialized successfully.")
            except ImportError:
                logger.warning("Groq package not installed. Run 'pip install groq' to enable LLM features.")
                self.client = None
                self.is_ready = False
            except Exception as e:
                logger.error(f"Failed to initialize Groq Client: {e}")
                self.client = None
                self.is_ready = False
        else:
            logger.warning("GROQ_API_KEY not found in environment. LLM synthesis will fail until set.")
            self.client = None
            self.is_ready = False

    def condense_question(self, question: str, history_text: str) -> str:
        """Rewrites a conversational follow-up into a standalone retrieval query."""
        if not history_text or not self.client:
            return question

        candidate_models = [settings.CONDENSE_MODEL, "openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
        candidate_models = list(dict.fromkeys(candidate_models))

        for model_name in candidate_models:
            try:
                completion = self.client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": CONDENSE_PROMPT},
                        {"role": "user", "content": f"Conversation history:\n{history_text}\n\nLatest message: {question}\n\nStandalone query:"},
                    ],
                    temperature=0.0,
                    max_tokens=160,
                )
                rewritten = (completion.choices[0].message.content or "").strip().strip('"')
                
                # Guard against overly chatty or invalid rewrite
                if not rewritten or len(rewritten) > 4 * len(question) + 200:
                    return question
                return rewritten
            except Exception as e:
                logger.warning(f"Question condensation with model '{model_name}' failed: {e}. Trying fallback...")

        return question

    def generate_clinical_answer(
        self,
        question: str,
        context: str,
        history_text: str = ""
    ) -> Tuple[str, str, Optional[str]]:
        """Invokes Groq LLM with clinical pathologist prompt and returns (raw_answer, answer_body, confidence)."""
        if not self.client:
            raise RuntimeError("Groq LLM client is not initialized. Please configure GROQ_API_KEY in .env.")

        user_blocks = []
        if history_text:
            user_blocks.append(f"Conversation History (for reference resolution only):\n{history_text}")
        user_blocks.append(f"Context Chunks & Guidelines:\n{context}")
        user_blocks.append(f"Question: {question}")
        user_content = "\n\n".join(user_blocks)

        candidate_models = [settings.GROQ_MODEL, "openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
        # Remove duplicates while preserving order
        candidate_models = list(dict.fromkeys(candidate_models))

        last_error = None
        for model_name in candidate_models:
            try:
                chat_completion = self.client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=settings.TEMPERATURE
                )

                raw_answer = chat_completion.choices[0].message.content.strip()
                answer_body, confidence = split_confidence(raw_answer)
                return raw_answer, answer_body, confidence
            except Exception as e:
                last_error = e
                logger.warning(f"Generation with model '{model_name}' failed: {e}. Trying fallback...")

        raise last_error or RuntimeError("All candidate Groq models failed.")


# Global LLM Service instance
llm_service = LLMService()
