import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
from difflib import SequenceMatcher
from datetime import datetime

import streamlit as st
import pandas as pd
import networkx as nx
from openai import OpenAI


# -----------------------------
# Core Graph Retrieval
# -----------------------------
class GraphRetriever:
    """Retrieves relevant knowledge from the graph with fuzzy matching."""

    def __init__(self, graph_data: Dict[str, Any]):
        self.graph_data = graph_data
        self.triplets: List[Dict[str, Any]] = []
        self.networkx_graph: Optional[nx.DiGraph] = None

        # Indexes for fast retrieval
        self.entity_to_triplets = defaultdict(list)
        self.relation_to_triplets = defaultdict(list)
        self.all_entities = set()
        self.all_relations = set()

        self._load_and_index()

    def _load_and_index(self) -> None:
        self.triplets = self.graph_data.get("final_triplets", [])
        self.networkx_graph = nx.DiGraph()

        for idx, triplet in enumerate(self.triplets):
            entity1 = (triplet.get("entity1") or "").strip()
            entity2 = (triplet.get("entity2") or "").strip()
            relation = (triplet.get("relation") or "").strip()
            if not all([entity1, entity2, relation]):
                continue

            consensus_score = float(triplet.get("consensus_score", 0.5))
            paper_count = int(triplet.get("paper_count", 1))

            self.networkx_graph.add_edge(
                entity1,
                entity2,
                relation=relation,
                consensus_score=consensus_score,
                paper_count=paper_count,
                triplet_index=idx,
            )

            self.entity_to_triplets[entity1.lower()].append(idx)
            self.entity_to_triplets[entity2.lower()].append(idx)
            self.relation_to_triplets[relation.lower()].append(idx)

            self.all_entities.add(entity1)
            self.all_entities.add(entity2)
            self.all_relations.add(relation)

    def fuzzy_match_entity(self, query: str, threshold: float = 0.6) -> List[str]:
        query_lower = query.lower().strip()
        if not query_lower:
            return []

        matches = []
        for entity in self.all_entities:
            entity_lower = entity.lower()

            if query_lower == entity_lower:
                matches.append((entity, 1.0))
                continue

            if query_lower in entity_lower or entity_lower in query_lower:
                matches.append((entity, 0.9))
                continue

            query_words = set(query_lower.split())
            entity_words = set(entity_lower.split())
            if query_words & entity_words:
                overlap = len(query_words & entity_words) / max(len(query_words), len(entity_words))
                if overlap >= 0.5:
                    matches.append((entity, 0.7 + overlap * 0.2))
                    continue

            ratio = SequenceMatcher(None, query_lower, entity_lower).ratio()
            if ratio >= threshold:
                matches.append((entity, ratio * 0.8))

        matches.sort(key=lambda x: x[1], reverse=True)
        return [m[0] for m in matches[:10]]

    def comprehensive_search(self, query: str, max_results: int = 30) -> List[Dict[str, Any]]:
        query_lower = query.lower().strip()
        if not query_lower:
            return []

        query_words = query_lower.split()
        relevant_indices = set()

        # Search single words
        for word in query_words:
            if len(word) > 2:
                for entity in self.fuzzy_match_entity(word):
                    idxs = self.entity_to_triplets.get(entity.lower(), [])
                    relevant_indices.update(idxs)

        # Search short phrases (2-3 words)
        for i in range(len(query_words)):
            for j in range(i + 1, min(i + 4, len(query_words) + 1)):
                phrase = " ".join(query_words[i:j])
                if len(phrase) > 3:
                    for entity in self.fuzzy_match_entity(phrase):
                        idxs = self.entity_to_triplets.get(entity.lower(), [])
                        relevant_indices.update(idxs)

        results = []
        for idx in relevant_indices:
            if 0 <= idx < len(self.triplets):
                results.append(self.triplets[idx])

        # Sort by "support strength"
        results.sort(
            key=lambda x: float(x.get("consensus_score", 0)) * int(x.get("paper_count", 1)),
            reverse=True,
        )

        return results[:max_results]


# -----------------------------
# Hybrid Chatbot
# -----------------------------
class HybridGraphChatbot:
    def __init__(self, retriever: GraphRetriever, api_key: str, model: str):
        if not api_key:
            raise ValueError("OpenAI API key is missing.")
        self.retriever = retriever
        self.client = OpenAI(api_key=api_key)
        self.model = model

    @staticmethod
    def format_triplets_for_llm(triplets: List[Dict[str, Any]]) -> str:
        if not triplets:
            return "No relevant triplets found in the knowledge graph."

        formatted = "KNOWLEDGE GRAPH DATA (From Research Papers):\n\n"
        for i, t in enumerate(triplets, 1):
            entity1 = t.get("entity1", "N/A")
            relation = t.get("relation", "N/A")
            entity2 = t.get("entity2", "N/A")
            consensus = float(t.get("consensus_score", 0.5))
            papers = int(t.get("paper_count", 1))

            formatted += f"[{i}] {entity1} --[{relation}]--> {entity2}\n"
            formatted += f"    (Consensus: {consensus:.2f}, Papers: {papers})\n\n"
        return formatted

    @staticmethod
    def triplets_to_dataframe(triplets: List[Dict[str, Any]]) -> pd.DataFrame:
        # Deduplicate (entity1, relation, entity2)
        seen = set()
        rows = []
        for t in triplets:
            e1 = (t.get("entity1") or "").strip()
            r = (t.get("relation") or "").strip()
            e2 = (t.get("entity2") or "").strip()
            key = (e1.lower(), r.lower(), e2.lower())
            if not e1 or not r or not e2 or key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "Entity 1": e1,
                    "Relation": r,
                    "Entity 2": e2,
                    # "Consensus": float(t.get("consensus_score", 0.5)),
                    # "Papers": int(t.get("paper_count", 1)),
                }
            )
        return pd.DataFrame(rows)

    def handle_command(self, command: str) -> str:
        cmd = command.lower().strip()

        if cmd in ["/help", "help"]:
            return (
                "📋 **Commands**\n\n"
                "- `/search <term>` – search triplets\n"
                "- `/stats` – graph statistics\n"
                "- `/relations` – list relation types\n"
                "- `/entities` – sample entities\n"
                "- `/clear` – clear chat\n"
                "- `/help` – show help\n"
            )

        if cmd == "/stats":
            g = self.retriever.networkx_graph
            comps = nx.number_weakly_connected_components(g) if g is not None else 0
            return (
                f"📊 **Knowledge Graph Stats**\n\n"
                f"- Entities: **{len(self.retriever.all_entities)}**\n"
                f"- Relations: **{len(self.retriever.all_relations)}**\n"
                f"- Triplets: **{len(self.retriever.triplets)}**\n"
                f"- Weakly connected components: **{comps}**\n"
            )

        if cmd == "/relations":
            rels = sorted(list(self.retriever.all_relations))
            return "🔗 **Relationship Types (sample)**\n\n" + "\n".join(f"- {r}" for r in rels[:50])

        if cmd == "/entities":
            ents = sorted(list(self.retriever.all_entities))
            return "🏷️ **Entities (sample)**\n\n" + "\n".join(f"- {e}" for e in ents[:50])

        if cmd == "/clear":
            return "__CLEAR__"

        if cmd.startswith("/search "):
            term = command[8:].strip()
            results = self.retriever.comprehensive_search(term, max_results=15)
            if not results:
                return f"❌ No results found for `{term}`."
            lines = [f"🔍 **Search results for** `{term}`:\n"]
            for i, t in enumerate(results, 1):
                lines.append(
                    f"{i}. {t.get('entity1','N/A')} — **{t.get('relation','N/A')}** → {t.get('entity2','N/A')} "
                    f"(Papers: {t.get('paper_count',1)}, Consensus: {float(t.get('consensus_score',0)):.2f})"
                )
            return "\n".join(lines)

        return "Unknown command. Type `/help`."

    def chat(self, user_query: str, max_triplets: int, temperature: float) -> Dict[str, Any]:
        # Commands
        if user_query.strip().lower().startswith("/"):
            cmd_result = self.handle_command(user_query.strip())
            return {"answer": cmd_result, "triplets": []}

        relevant_triplets = self.retriever.comprehensive_search(user_query, max_results=max_triplets)
        graph_context = self.format_triplets_for_llm(relevant_triplets)

        system_prompt = """You are an expert assistant for Aerosol Jet Printing (AJP) research with access to a knowledge graph extracted from research papers.

YOUR CAPABILITIES:
1. You have access to specific research findings (triplets from papers)
2. You have general physics and engineering knowledge
3. You can INFER and REASON beyond what's explicitly stated

HOW TO ANSWER:
1. PRIMARY SOURCE: Use the provided knowledge graph triplets when available
2. INFERENCE: Make logical inferences based on the triplets and physics principles
3. REASONING: Explain WHY relationships exist using your physics knowledge
4. CONNECTIONS: Connect concepts even if not directly linked in the graph

CRITICAL FORMATTING RULES:
1. Use SECTION HEADERS (bold with **) to organize your answer by topic
2. Cite triplets using [X] where X is the number - e.g., [1], [5], [12]
3. Structure: Introduction → Section 1 → Section 2 → Physics Perspective → Summary
"""

        user_message = f"""USER QUESTION:
{user_query}

{graph_context}

Please answer with clear SECTION HEADERS and [X] citations.
"""

        messages = [{"role": "system", "content": system_prompt}]
        # Add short history
        history = st.session_state.get("history_for_llm", [])
        for ex in history[-3:]:
            messages.append({"role": "user", "content": ex["user"]})
            messages.append({"role": "assistant", "content": ex["assistant"]})
        messages.append({"role": "user", "content": user_message})

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1200,
            temperature=temperature,
        )

        answer = resp.choices[0].message.content.strip()

        # store minimal history for LLM continuity
        history.append({"user": user_query, "assistant": answer, "ts": datetime.now().isoformat()})
        st.session_state["history_for_llm"] = history

        return {"answer": answer, "triplets": relevant_triplets}


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="AJP Graph Chatbot - By Bhaskar", page_icon="🤖", layout="wide")

st.title("🤖 AJP Knowledge Graph Chatbot - By Bhaskar")
st.caption("Graph triplets (papers) + LLM physics reasoning")

with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")

    model = st.selectbox("Model", options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
    max_triplets = st.slider("Max triplets to retrieve", min_value=5, max_value=50, value=30, step=5)

    st.divider()
    st.subheader("📄 Knowledge Graph JSON")
    uploaded = st.file_uploader("Upload merged_triplets.json", type=["json"])

    st.info(
        "Upload the JSON produced by your pipeline (must include key `final_triplets`).\n\n"
        "Then enter your OpenAI API key and start chatting."
    )

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "history_for_llm" not in st.session_state:
    st.session_state["history_for_llm"] = []

# Load graph
retriever = None
if uploaded is not None:
    try:
        graph_data = json.loads(uploaded.read().decode("utf-8"))
        retriever = GraphRetriever(graph_data)
        st.success(
            f"Loaded graph ✅ Triplets: {len(retriever.triplets)}, "
            f"Entities: {len(retriever.all_entities)}, Relations: {len(retriever.all_relations)}"
        )
    except Exception as e:
        st.error(f"Failed to load JSON: {e}")

# Render existing chat
for m in st.session_state["chat_messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("triplets_df") is not None and not m["triplets_df"].empty:
            st.dataframe(m["triplets_df"], use_container_width=True)

# Input
prompt = st.chat_input("Ask a question (or use /help, /stats, /search ...)")
if prompt:
    if retriever is None:
        st.error("Please upload your knowledge graph JSON first.")
        st.stop()
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
        st.stop()

    # user message
    st.session_state["chat_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # assistant message
    bot = HybridGraphChatbot(retriever=retriever, api_key=api_key, model=model)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = bot.chat(prompt, max_triplets=max_triplets, temperature=temperature)

        answer = result["answer"]

        # handle /clear
        if answer == "__CLEAR__":
            st.session_state["chat_messages"] = []
            st.session_state["history_for_llm"] = []
            st.rerun()

        st.markdown(answer)

        df = bot.triplets_to_dataframe(result["triplets"])
        if not df.empty:
            st.markdown("### 📊 Relevant Triplets From Knowledge Graph")
            st.dataframe(df, use_container_width=True)

    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": answer,
            "triplets_df": df,
        }
    )
