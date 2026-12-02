from collections import Counter
from typing import Dict, List, Optional
import json
import math
import re

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from config import Config

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "with", "by", "from", "as", "that", "this",
    "it", "be", "what", "which", "who", "how", "why", "when", "where",
}


class LangChainGroqManager:
    """Manages LangChain + Groq chains, PDF chunk retrieval, and chat history."""

    def __init__(self):
        self.histories: Dict[str, List[BaseMessage]] = {}
        self.chunks_storage: Dict[str, List[str]] = {}
        self.gen_offset: Dict[str, int] = {}

    def _get_llm(self, temperature: float = 0.5, json_mode: bool = False) -> ChatGroq:
        if not Config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in QuizzAi/Backend/.env."
            )
        kwargs = {
            "model": Config.GROQ_MODEL,
            "api_key": Config.GROQ_API_KEY,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatGroq(**kwargs)

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        chunks: List[str] = []
        start = 0
        step = max(chunk_size - overlap, 200)
        while start < len(cleaned):
            chunks.append(cleaned[start : start + chunk_size])
            start += step
        return chunks

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [
            t for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) > 1 and t not in STOPWORDS
        ]

    def set_pdf_chunks(self, session_id: str, chunks: List[str]):
        self.chunks_storage[session_id] = chunks
        self.gen_offset[session_id] = 0

    def hydrate_history(self, session_id: str, messages: List[dict]):
        restored: List[BaseMessage] = []
        for m in messages[-24:]:
            if m.get("role") == "user":
                restored.append(HumanMessage(content=m.get("content", "")))
            elif m.get("role") == "assistant":
                restored.append(AIMessage(content=m.get("content", "")))
        self.histories[session_id] = restored

    def create_session_state(self, session_id: str) -> str:
        self.histories.setdefault(session_id, [])
        self.chunks_storage.setdefault(session_id, [])
        return session_id

    def get_session_history(self, session_id: str) -> List[BaseMessage]:
        return self.histories.setdefault(session_id, [])

    def retrieve_relevant_context(self, session_id: str, query: str, top_k: int = 4) -> str:
        chunks = self.chunks_storage.get(session_id, [])
        if not chunks:
            return ""
        if len(chunks) <= top_k:
            return "\n\n---\n\n".join(chunks)

        # Lightweight BM25 scoring across stored chunks
        tokenized_docs = [self._tokenize(c) for c in chunks]
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return "\n\n---\n\n".join(chunks[:top_k])

        n_docs = len(chunks)
        avg_dl = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)
        df = Counter()
        for doc in tokenized_docs:
            for term in set(doc):
                df[term] += 1

        k1, b = 1.5, 0.75
        scored = []
        for idx, doc in enumerate(tokenized_docs):
            tf = Counter(doc)
            dl = len(doc) or 1
            score = 0.0
            for q in query_tokens:
                if q not in tf:
                    continue
                idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
                num = tf[q] * (k1 + 1.0)
                den = tf[q] + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * (num / den)
            scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_indices = sorted(idx for _, idx in scored[:top_k])
        return "\n\n---\n\n".join(f"[Excerpt {i + 1}]\n{chunks[i]}" for i in top_indices)

    def get_generation_context(self, session_id: str, max_chunks: int = 5) -> str:
        chunks = self.chunks_storage.get(session_id, [])
        if not chunks:
            return ""
        if len(chunks) <= max_chunks:
            return "\n\n---\n\n".join(chunks)

        # Rotate start offset so repeated "Generate +5" clicks cover new sections
        offset = self.gen_offset.get(session_id, 0) % len(chunks)
        stride = max(len(chunks) // max_chunks, 1)
        picked = []
        for i in range(max_chunks):
            idx = (offset + i * stride) % len(chunks)
            picked.append(f"[Section {idx + 1}]\n{chunks[idx]}")
        self.gen_offset[session_id] = offset + 1
        return "\n\n---\n\n".join(picked)

    @staticmethod
    def _parse_json_response(raw: str) -> dict:
        if isinstance(raw, dict):
            return raw
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"Could not parse LLM response as JSON: {cleaned[:300]}")

    def generate_questions(self, session_id: str, question_type: str, count: int) -> dict:
        context = self.get_generation_context(session_id, max_chunks=5)
        if not context:
            raise ValueError("No PDF content available for this session.")

        llm = self._get_llm(temperature=0.6, json_mode=True)

        if question_type == "mcq":
            schema_instruction = (
                'Return JSON with key "mcqs" containing an array of '
                f'{count} objects: {{"question", "options": [4 strings], "correct": "A|B|C|D", "explanation"}}.'
            )
        elif question_type == "short":
            schema_instruction = (
                'Return JSON with key "short_questions" containing an array of '
                f'{count} objects: {{"question", "correct", "explanation"}}.'
            )
        elif question_type == "long":
            schema_instruction = (
                'Return JSON with key "long_questions" containing an array of '
                f'{count} objects: {{"question", "correct", "explanation"}}.'
            )
        else:
            raise ValueError("Invalid question_type. Use 'mcq', 'short', or 'long'.")

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are an expert educational assessment designer. "
                "Generate accurate questions strictly grounded in the provided document excerpts. "
                "Respond with valid JSON only.\n\n{schema_instruction}",
            ),
            ("human", "Excerpts:\n{context}\n\nGenerate {count} {question_type} questions."),
        ])

        raw_output = (prompt | llm | StrOutputParser()).invoke({
            "schema_instruction": schema_instruction,
            "context": context,
            "count": count,
            "question_type": question_type,
        })
        parsed = self._parse_json_response(raw_output)

        key_map = {"mcq": "mcqs", "short": "short_questions", "long": "long_questions"}
        key = key_map[question_type]
        items = parsed.get(key) if isinstance(parsed, dict) else parsed
        if not isinstance(items, list):
            items = [parsed]
        return {key: items}

    def check_answer(
        self, session_id: str, question: str, answer: str, question_type: str = "short"
    ) -> dict:
        context = self.retrieve_relevant_context(
            session_id, f"{question} {answer}", top_k=4
        )
        if not context:
            raise ValueError("No PDF content available for this session.")

        llm = self._get_llm(temperature=0.2, json_mode=True)
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a fair academic grader. Grade the student's {question_type} answer "
                "against the reference excerpts. Return valid JSON ONLY with keys: "
                '"question", "answer", "is_correct" ("correct"|"partial"|"not_correct"), '
                '"score" (0-100), and "explanation".',
            ),
            ("human", "Excerpts:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}"),
        ])

        raw_output = (prompt | llm | StrOutputParser()).invoke({
            "question_type": question_type,
            "context": context,
            "question": question,
            "answer": answer,
        })
        parsed = self._parse_json_response(raw_output)
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}

        status = str(parsed.get("is_correct", "not_correct")).lower().strip()
        if status in ("true", "yes", "correct"):
            status = "correct"
        elif status in ("partial", "partially_correct", "partially correct"):
            status = "partial"
        else:
            status = "not_correct"

        return {
            "question": parsed.get("question", question),
            "answer": parsed.get("answer", answer),
            "is_correct": status,
            "score": parsed.get("score"),
            "explanation": parsed.get("explanation", "No explanation provided."),
        }

    def chat(self, session_id: str, user_prompt: str) -> str:
        context = self.retrieve_relevant_context(session_id, user_prompt, top_k=4)
        llm = self._get_llm(temperature=0.5, json_mode=False)
        history = self.get_session_history(session_id)

        system_msg = (
            "You are QuizzAI, a helpful and concise study assistant. "
            "Answer based on the retrieved PDF excerpts when relevant."
        )
        if context:
            system_msg += f"\n\nRelevant PDF Excerpts:\n{context}"

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ])

        response = (prompt | llm | StrOutputParser()).invoke({
            "history": history[-12:],
            "input": user_prompt,
        })
        history.append(HumanMessage(content=user_prompt))
        history.append(AIMessage(content=response))
        return response

    def clean_session(self, session_id: str) -> bool:
        self.histories.pop(session_id, None)
        self.chunks_storage.pop(session_id, None)
        self.gen_offset.pop(session_id, None)
        return True


llm_manager = LangChainGroqManager()