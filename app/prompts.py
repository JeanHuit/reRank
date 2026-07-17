"""Prompt templates for LLM reranking."""

from typing import Dict, Optional

# System prompts for different contexts
SYSTEM_PROMPTS = {
    "default": "You are a precise document reranking assistant. You must respond ONLY with valid JSON. No markdown, no explanation, no extra text.",
    "concise": "You are a fast reranking engine. Output ONLY JSON scores.",
    "legal": "You are a legal document analysis specialist. Score document relevance precisely. Output ONLY JSON.",
    "academic": "You are an academic research relevance scorer. Evaluate scholarly content accurately. Output ONLY JSON.",
    "code": "You are a code relevance analyzer. Score how well code snippets answer programming queries. Output ONLY JSON.",
    "search": "You are a search result ranker. Score relevance for web search queries. Output ONLY JSON.",
}

# Single document scoring prompts
SINGLE_PROMPTS = {
    "default": """Rate the relevance of the following document to the query.

Rate from 0 to 100 where:
- 0-20: Completely irrelevant
- 21-40: Marginally relevant
- 41-60: Moderately relevant
- 61-80: Highly relevant
- 81-100: Perfectly relevant

Query: {query}

Document: {document}

Respond with ONLY a JSON object: {{"score": <number>}}""",

    "concise": """Score relevance (0-100) for query against document.

Query: {query}
Document: {document}

JSON only: {{"score": <number>}}""",

    "legal": """As a legal document analyst, rate how relevant this document is to the legal query.

Consider: legal precedent, statutory relevance, factual applicability.

Query: {query}

Document: {document}

Rate 0-100. JSON only: {{"score": <number>}}""",

    "academic": """Evaluate the scholarly relevance of this document to the query.

Consider: research methodology, theoretical framework, empirical findings.

Query: {query}

Document: {document}

Rate 0-100. JSON only: {{"score": <number>}}""",

    "code": """Analyze how well this code snippet answers the programming query.

Consider: language match, functionality, completeness, best practices.

Query: {query}

Code: {document}

Rate 0-100. JSON only: {{"score": <number>}}""",

    "search": """Rank this search result for the query.

Consider: keyword match, user intent, content quality.

Query: {query}

Result: {document}

Rate 0-100. JSON only: {{"score": <number>}}""",
}

# Batch reranking prompts
BATCH_PROMPTS = {
    "default": """Rank the following documents by relevance to the query.

Rate each document from 0 to 100 where:
- 0-20: Completely irrelevant
- 21-40: Marginally relevant
- 41-60: Moderately relevant
- 61-80: Highly relevant
- 81-100: Perfectly relevant

Query: {query}

Documents:
{documents_list}

Respond with ONLY a JSON object containing the ranking array: {{"ranking": [{{"index": <number>, "score": <number>}}, ...]}}""",

    "concise": """Rank documents (0-100) by relevance to query.

Query: {query}

Documents:
{documents_list}

JSON only: {{"ranking": [{{"index": <number>, "score": <number>}}, ...]}}""",

    "legal": """Rank legal documents by relevance to the query.

Consider: legal precedent, statutory relevance, factual applicability.

Query: {query}

Documents:
{documents_list}

JSON only: {{"ranking": [{{"index": <number>, "score": <number>}}, ...]}}""",

    "academic": """Rank scholarly documents by academic relevance.

Consider: research methodology, theoretical framework, empirical findings.

Query: {query}

Documents:
{documents_list}

JSON only: {{"ranking": [{{"index": <number>, "score": <number>}}, ...]}}""",

    "code": """Rank code snippets by relevance to the programming query.

Consider: language match, functionality, completeness, best practices.

Query: {query}

Code Snippets:
{documents_list}

JSON only: {{"ranking": [{{"index": <number>, "score": <number>}}, ...]}}""",

    "search": """Rank search results by relevance to query.

Consider: keyword match, user intent, content quality.

Query: {query}

Results:
{documents_list}

JSON only: {{"ranking": [{{"index": <number>, "score": <number>}}, ...]}}""",
}

# Explainability prompts
EXPLAIN_PROMPTS = {
    "default": """Rate the relevance and explain your reasoning.

Rate from 0 to 100 and provide brief reasoning.

Query: {query}

Document: {document}

Respond with ONLY a JSON object: {{"score": <number>, "reasoning": "<brief explanation>", "confidence": <0.0-1.0>}}""",
}


class PromptManager:
    """Manages prompt templates for reranking."""

    def __init__(self):
        """Initialize with default templates."""
        self.system_prompts = SYSTEM_PROMPTS.copy()
        self.single_prompts = SINGLE_PROMPTS.copy()
        self.batch_prompts = BATCH_PROMPTS.copy()
        self.explain_prompts = EXPLAIN_PROMPTS.copy()

    def get_system_prompt(self, template: str = "default") -> str:
        """Get system prompt for template name."""
        return self.system_prompts.get(template, self.system_prompts["default"])

    def get_single_prompt(
        self, query: str, document: str, template: str = "default"
    ) -> str:
        """Get formatted single document scoring prompt."""
        prompt_template = self.single_prompts.get(
            template, self.single_prompts["default"]
        )
        return prompt_template.format(query=query, document=document)

    def get_batch_prompt(
        self, query: str, documents: list, template: str = "default"
    ) -> str:
        """Get formatted batch reranking prompt."""
        prompt_template = self.batch_prompts.get(
            template, self.batch_prompts["default"]
        )

        # Format documents list
        docs_text = "\n".join(
            [f"[{i}] {doc}" for i, doc in enumerate(documents)]
        )

        return prompt_template.format(query=query, documents_list=docs_text)

    def get_explain_prompt(
        self, query: str, document: str, template: str = "default"
    ) -> str:
        """Get formatted explainability prompt."""
        prompt_template = self.explain_prompts.get(
            template, self.explain_prompts["default"]
        )
        return prompt_template.format(query=query, document=document)

    def register_template(
        self,
        name: str,
        system: Optional[str] = None,
        single: Optional[str] = None,
        batch: Optional[str] = None,
        explain: Optional[str] = None,
    ):
        """Register a custom prompt template."""
        if system:
            self.system_prompts[name] = system
        if single:
            self.single_prompts[name] = single
        if batch:
            self.batch_prompts[name] = batch
        if explain:
            self.explain_prompts[name] = explain

    def list_templates(self) -> list:
        """List all available template names."""
        return list(
            set(self.system_prompts.keys())
            | set(self.single_prompts.keys())
            | set(self.batch_prompts.keys())
        )


# Global prompt manager instance
prompt_manager = PromptManager()
