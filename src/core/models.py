import json
import os
import re
from typing import Dict, List, Optional, Tuple, Union

import requests


class CitationExtractor:
    """
    Extract citations from paper abstracts using pattern matching and NER.
    """
    
    def __init__(self):
        """Initialize citation extractor."""
        self.known_authors = {
            'Vaswani': 2017,
            'Devlin': 2018,
            'Radford': 2018,
            'Brown': 2020,
            'Touvron': 2023,
            'Dosovitskii': 2020,
            'He': 2015,
            'LeCun': 2015,
            'Hinton': 2012,
            'Krizhevsky': 2012,
        }
    
    def extract_citations(self, text: str) -> List[Dict]:
        """
        Extract citations from text.
        
        Args:
            text: Input text (abstract)
        
        Returns:
            List of citation dictionaries with author and year
        """
        citations = []
        
        # Pattern 1: Author Year format
        author_year_pattern = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+et\s+al)?)\s+(\d{4})'
        matches = re.finditer(author_year_pattern, text)
        
        for match in matches:
            author, year = match.groups()
            citations.append({
                'author': author.strip(),
                'year': int(year),
                'pattern': 'author_year',
                'text_snippet': match.group()
            })
        
        # Pattern 2: Known papers
        for author, typical_year in self.known_authors.items():
            if author in text:
                # Try to find year near author name
                year_match = re.search(f'{author}.*?(\\d{{4}})', text)
                year = int(year_match.group(1)) if year_match else typical_year
                
                citations.append({
                    'author': author,
                    'year': year,
                    'pattern': 'known_paper',
                    'text_snippet': author
                })
        
        # Remove duplicates
        seen = set()
        unique_citations = []
        for c in citations:
            key = (c['author'], c['year'])
            if key not in seen:
                seen.add(key)
                unique_citations.append(c)
        
        return unique_citations
    
    def extract_from_paper(self, paper_dict: Dict) -> Dict:
        """
        Extract citations from paper dictionary.
        
        Args:
            paper_dict: Paper with 'title' and 'summary' keys
        
        Returns:
            Paper dict with 'citations' key added
        """
        text = f"{paper_dict.get('title', '')} {paper_dict.get('summary', '')}"
        citations = self.extract_citations(text)
        
        paper_dict['citations'] = citations
        return paper_dict
    
    def batch_extract(self, papers: List[Dict]) -> List[Dict]:
        """Extract citations from multiple papers."""
        return [self.extract_from_paper(p) for p in papers]


class GenealogySynthesizer:
    """
    Synthesize grounded genealogy narratives with an AURA-style claim verification step.
    """

    _STOPWORDS = frozenset({
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
        "in", "into", "is", "it", "its", "may", "might", "more", "most", "of",
        "on", "or", "other", "our", "out", "over", "paper", "papers", "research",
        "shows", "show", "such", "than", "that", "the", "their", "them", "these",
        "they", "this", "those", "through", "to", "use", "used", "using", "via",
        "was", "we", "were", "what", "when", "where", "which", "while", "who",
        "with", "work", "works", "study", "studies", "method", "methods", "model",
        "models", "approach", "approaches", "builds", "cites", "cited", "citing",
        "influence", "influences", "influenced", "based", "related", "recent",
    })

    def __init__(self, api_token: Optional[str] = None, model_name: Optional[str] = None):
        """
        Initialize genealogy synthesizer.

        Args:
            api_token: HuggingFace API token (defaults to HF_API_TOKEN env var)
            model_name: HuggingFace model ID (defaults to LLM_MODEL env var)
        """
        self.api_token = api_token if api_token is not None else os.getenv("HF_API_TOKEN")
        self.model_name = model_name or os.getenv("LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.1")
        self.api_url = f"https://router.huggingface.co/hf-inference/models/{self.model_name}"

    def _call_hf_api(self, prompt: str, max_tokens: int = 350) -> Optional[str]:
        """Call HuggingFace Inference API."""
        if not self.api_token:
            return None

        headers = {"Authorization": f"Bearer {self.api_token}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": 0.2,
                "return_full_text": False,
            },
        }

        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()

            if isinstance(result, list) and len(result) > 0:
                text = result[0].get("generated_text", "")
                if text.startswith(prompt):
                    text = text[len(prompt):]
                return text.strip() or None
            return None
        except Exception as e:
            print(f"API Error: {e}")
            return None

    @staticmethod
    def _normalize_paper_record(item: Union[str, Dict]) -> Dict:
        """Normalize a title string or paper dict into a uniform record."""
        if isinstance(item, str):
            return {
                "title": item,
                "summary": "",
                "authors": "",
                "published": "",
                "citation_sentences": [],
            }
        summary = item.get("summary") or item.get("abstract") or ""
        raw_sentences = item.get("citation_sentences") or item.get("citation_context") or []
        if isinstance(raw_sentences, str):
            raw_sentences = [raw_sentences] if raw_sentences.strip() else []
        return {
            "paper_id": item.get("paper_id"),
            "title": str(item.get("title", "Unknown")),
            "summary": "" if summary is None else str(summary),
            "authors": str(item.get("authors", "")),
            "published": str(item.get("published", "")),
            "citation_sentences": [str(s).strip() for s in raw_sentences if str(s).strip()],
        }

    @staticmethod
    def _format_paper_block(record: Dict, role_label: str, max_abstract_chars: int = 500) -> str:
        """Format a single paper with title, metadata, abstract, and citation sentences."""
        year = str(record.get("published", ""))[:4]
        header = f"- {role_label}: \"{record['title']}\""
        if year and year.isdigit():
            header += f" ({year})"
        lines = [header]

        abstract = record.get("summary", "").strip()
        if abstract:
            snippet = abstract[:max_abstract_chars] + ("..." if len(abstract) > max_abstract_chars else "")
            lines.append(f"  Abstract: {snippet}")

        sentences = record.get("citation_sentences", [])
        if sentences:
            for sent in sentences[:3]:
                lines.append(f"  Citation context: \"{sent}\"")

        return "\n".join(lines)

    def build_genealogy_prompt(
        self,
        paper: Union[str, Dict],
        ancestors: List[Union[str, Dict]],
        descendants: List[Union[str, Dict]],
        max_neighbors: int = 8,
    ) -> Tuple[str, Dict]:
        """
        Build a grounded prompt containing abstracts and citation sentences for the target paper,
        its cited ancestors, and its citing descendants.
        """
        target = self._normalize_paper_record(paper)
        norm_ancestors = [self._normalize_paper_record(a) for a in (ancestors or [])[:max_neighbors]]
        norm_descendants = [self._normalize_paper_record(d) for d in (descendants or [])[:max_neighbors]]

        target_block = self._format_paper_block(target, "Target Paper", max_abstract_chars=800)
        ancestors_block = (
            "\n".join(self._format_paper_block(a, "Cited Ancestor") for a in norm_ancestors)
            if norm_ancestors
            else "- None recorded in corpus."
        )
        descendants_block = (
            "\n".join(self._format_paper_block(d, "Citing Descendant") for d in norm_descendants)
            if norm_descendants
            else "- None recorded in corpus."
        )

        prompt = f"""You are a scientific literature analyst. Write a concise 3-4 sentence intellectual lineage narrative for the target paper below.

STRICT GROUNDING RULES:
1. Only state methods, findings, and relationships directly supported by the provided titles, abstracts, and citation contexts.
2. Explicitly name the papers you reference using their exact titles shown below.
3. Do NOT invent authors, years, benchmarks, datasets, or unstated claims.

TARGET PAPER:
{target_block}

CITED ANCESTORS (papers this work builds upon):
{ancestors_block}

CITING DESCENDANTS (papers building upon this work):
{descendants_block}

Grounded Narrative:"""

        evidence = {
            "target": target,
            "ancestors": norm_ancestors,
            "descendants": norm_descendants,
        }
        return prompt, evidence

    @staticmethod
    def _split_claims(narrative: str) -> List[str]:
        """Split a narrative into atomic sentence-level claims."""
        if not narrative:
            return []
        cleaned = re.sub(r"\s+", " ", narrative).strip()
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    @classmethod
    def _content_tokens(cls, text: str) -> set:
        """Extract normalized content tokens excluding common stopwords."""
        tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
        return {t for t in tokens if t not in cls._STOPWORDS}

    @staticmethod
    def _extract_year_mentions(text: str) -> List[str]:
        return re.findall(r"\b(?:19|20)\d{2}\b", text)

    @staticmethod
    def _extract_quoted_titles(text: str) -> List[str]:
        return [m.strip() for m in re.findall(r'"([^"]{6,})"', text)]

    def _deterministic_verify_claims(
        self,
        claims: List[str],
        evidence: Dict,
    ) -> Dict:
        """
        Verify each narrative claim deterministically against evidence titles, abstracts,
        and citation sentences (AURA-style claim grounding check).
        """
        docs = [evidence["target"], *evidence["ancestors"], *evidence["descendants"]]
        doc_records = []
        allowed_years = set()
        allowed_titles_lower = []

        for doc in docs:
            combined = " ".join([
                doc.get("title", ""),
                doc.get("summary", ""),
                " ".join(doc.get("citation_sentences", [])),
                doc.get("authors", ""),
            ])
            doc_records.append({
                "title": doc.get("title", ""),
                "tokens": self._content_tokens(combined),
                "text_lower": combined.lower(),
            })
            allowed_titles_lower.append(doc.get("title", "").lower())
            pub_years = self._extract_year_mentions(doc.get("published", "") + " " + combined)
            allowed_years.update(pub_years)

        supported_claims = []
        unsupported_claims = []
        flagged_entities = []

        for claim in claims:
            claim_tokens = self._content_tokens(claim)
            reasons = []

            # 1. Check year mentions against evidence years
            for yr in self._extract_year_mentions(claim):
                if allowed_years and yr not in allowed_years:
                    reasons.append(f"unverified year '{yr}'")
                    flagged_entities.append(yr)

            # 2. Check quoted paper titles against evidence titles
            for qtitle in self._extract_quoted_titles(claim):
                qlower = qtitle.lower()
                if not any(qlower in t or t in qlower for t in allowed_titles_lower if t):
                    # Also allow exact quote from an abstract or citation sentence
                    if not any(qlower in d["text_lower"] for d in doc_records):
                        reasons.append(f"unverified quote/title '{qtitle}'")
                        flagged_entities.append(qtitle)

            # 3. Check content-token grounding against best-matching evidence document + union
            all_evidence_tokens = set().union(*(d["tokens"] for d in doc_records)) if doc_records else set()
            if claim_tokens:
                overlap_all = len(claim_tokens & all_evidence_tokens) / len(claim_tokens)
                best_doc_refs = [
                    d["title"]
                    for d in doc_records
                    if d["tokens"] and (len(claim_tokens & d["tokens"]) / len(claim_tokens)) >= 0.30
                ]
            else:
                overlap_all = 0.0
                best_doc_refs = []

            if overlap_all < 0.35:
                reasons.append(f"low evidence overlap ({overlap_all:.2f})")

            if reasons:
                unsupported_claims.append({
                    "claim": claim,
                    "reason": "; ".join(reasons),
                    "overlap": round(overlap_all, 3),
                })
            else:
                supported_claims.append({
                    "claim": claim,
                    "evidence_refs": best_doc_refs[:3] or [evidence["target"]["title"]],
                    "overlap": round(overlap_all, 3),
                })

        total = len(claims)
        grounding_score = len(supported_claims) / total if total > 0 else 0.0

        return {
            "supported_claims": supported_claims,
            "unsupported_claims": unsupported_claims,
            "flagged_entities": sorted(set(flagged_entities)),
            "grounding_score": round(grounding_score, 3),
            "total_claims": total,
        }

    def _llm_verify_claims(self, claims: List[str], evidence: Dict) -> Optional[Dict[int, bool]]:
        """Run optional LLM verifier over extracted claims against evidence."""
        if not self.api_token or not claims:
            return None

        evidence_lines = [self._format_paper_block(evidence["target"], "Target", 600)]
        for anc in evidence["ancestors"]:
            evidence_lines.append(self._format_paper_block(anc, "Ancestor", 350))
        for desc in evidence["descendants"]:
            evidence_lines.append(self._format_paper_block(desc, "Descendant", 350))

        numbered_claims = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
        verify_prompt = f"""Verify whether each claim below is strictly supported by the evidence.
Reply with one line per claim in the exact format: "<number>: SUPPORTED" or "<number>: UNSUPPORTED - <reason>".

EVIDENCE:
{chr(10).join(evidence_lines)}

CLAIMS:
{numbered_claims}

VERDICTS:"""

        response = self._call_hf_api(verify_prompt, max_tokens=200)
        if not response:
            return None

        verdicts: Dict[int, bool] = {}
        for line in response.splitlines():
            m = re.match(r"^\s*(\d+)\s*[:\.\)]\s*(SUPPORTED|UNSUPPORTED)", line.strip(), re.IGNORECASE)
            if m:
                idx = int(m.group(1)) - 1
                verdicts[idx] = m.group(2).upper() == "SUPPORTED"
        return verdicts or None

    def _grounded_template_narrative(self, evidence: Dict) -> str:
        """Build a strictly grounded narrative directly from verified titles, abstracts, and citation sentences."""
        target = evidence["target"]
        ancestors = evidence["ancestors"]
        descendants = evidence["descendants"]

        parts = []
        target_summary = target.get("summary", "").strip()
        if target_summary:
            first_sent = target_summary.split(".")[0].strip()
            parts.append(f'"{target["title"]}" investigates: {first_sent}.')
        else:
            parts.append(f'"{target["title"]}" is the focal paper in this citation lineage.')

        if ancestors:
            anc_titles = ", ".join(f'"{a["title"]}"' for a in ancestors[:5])
            anc_contexts = [s for a in ancestors for s in a.get("citation_sentences", [])]
            if anc_contexts:
                parts.append(f'It builds upon cited prior work including {anc_titles} (citation context: "{anc_contexts[0]}").')
            else:
                parts.append(f"It builds upon cited prior work including {anc_titles}.")
        else:
            parts.append("No cited ancestor papers within the corpus were recorded for this paper.")

        if descendants:
            desc_titles = ", ".join(f'"{d["title"]}"' for d in descendants[:5])
            desc_contexts = [s for d in descendants for s in d.get("citation_sentences", [])]
            if desc_contexts:
                parts.append(f'Subsequent work citing this paper includes {desc_titles} (citation context: "{desc_contexts[0]}").')
            else:
                parts.append(f"Subsequent work citing this paper includes {desc_titles}.")
        else:
            parts.append("No citing descendant papers within the corpus were recorded yet.")

        return " ".join(parts)

    def verify_genealogy(
        self,
        narrative: str,
        paper: Union[str, Dict],
        ancestors: List[Union[str, Dict]],
        descendants: List[Union[str, Dict]],
    ) -> Dict:
        """
        Verify a generated genealogy narrative against source paper abstracts and citation sentences.
        Removes ungrounded claims and computes a grounding score.
        """
        _, evidence = self.build_genealogy_prompt(paper, ancestors, descendants)
        claims = self._split_claims(narrative)

        det_result = self._deterministic_verify_claims(claims, evidence)
        llm_verdicts = self._llm_verify_claims(claims, evidence)

        method = "llm+deterministic" if llm_verdicts is not None else "deterministic"

        if llm_verdicts is not None:
            # Promote any claim that LLM explicitly marked UNSUPPORTED into unsupported_claims
            llm_flagged_texts = {
                claims[idx]
                for idx, is_supported in llm_verdicts.items()
                if not is_supported and 0 <= idx < len(claims)
            }
            remaining_supported = []
            unsupported = list(det_result["unsupported_claims"])
            for item in det_result["supported_claims"]:
                if item["claim"] in llm_flagged_texts:
                    unsupported.append({
                        "claim": item["claim"],
                        "reason": "rejected by LLM claim verifier",
                        "overlap": item["overlap"],
                    })
                else:
                    remaining_supported.append(item)
            det_result["supported_claims"] = remaining_supported
            det_result["unsupported_claims"] = unsupported
            total = det_result["total_claims"]
            det_result["grounding_score"] = round(len(remaining_supported) / total, 3) if total > 0 else 0.0

        if det_result["supported_claims"]:
            verified_narrative = " ".join(c["claim"] for c in det_result["supported_claims"])
        else:
            verified_narrative = self._grounded_template_narrative(evidence)

        return {
            "verified": len(det_result["unsupported_claims"]) == 0 and det_result["total_claims"] > 0,
            "grounding_score": det_result["grounding_score"],
            "total_claims": det_result["total_claims"],
            "supported_claims": det_result["supported_claims"],
            "unsupported_claims": det_result["unsupported_claims"],
            "flagged_entities": det_result["flagged_entities"],
            "method": method,
            "verified_narrative": verified_narrative,
        }

    def synthesize_and_verify_genealogy(
        self,
        paper: Union[str, Dict],
        ancestors: List[Union[str, Dict]],
        descendants: List[Union[str, Dict]],
    ) -> Dict:
        """
        Generate a genealogy narrative grounded in abstracts and citation sentences,
        then verify every claim against the source evidence.
        """
        prompt, evidence = self.build_genealogy_prompt(paper, ancestors, descendants)
        draft = self._call_hf_api(prompt)

        if not draft:
            draft = self._grounded_template_narrative(evidence)

        verification = self.verify_genealogy(
            draft,
            evidence["target"],
            evidence["ancestors"],
            evidence["descendants"],
        )

        # Single repair pass if LLM produced unsupported claims
        if self.api_token and verification["unsupported_claims"]:
            bad_reasons = "; ".join(
                f'"{u["claim"]}" ({u["reason"]})'
                for u in verification["unsupported_claims"][:3]
            )
            repair_prompt = (
                f"{prompt}\n\nPrevious draft had unsupported claims: {bad_reasons}.\n"
                f"Rewrite strictly using only the provided titles, abstracts, and citation contexts:\n"
            )
            repaired = self._call_hf_api(repair_prompt)
            if repaired:
                recheck = self.verify_genealogy(
                    repaired,
                    evidence["target"],
                    evidence["ancestors"],
                    evidence["descendants"],
                )
                if recheck["grounding_score"] >= verification["grounding_score"]:
                    verification = recheck

        return {
            "narrative": verification["verified_narrative"],
            "verification": verification,
            "prompt": prompt,
        }

    def synthesize_genealogy(
        self,
        paper: Union[str, Dict],
        ancestors: List[Union[str, Dict]],
        descendants: List[Union[str, Dict]],
    ) -> str:
        """
        Create and verify a grounded narrative describing paper genealogy.
        """
        result = self.synthesize_and_verify_genealogy(paper, ancestors, descendants)
        return result["narrative"]
    
    def extract_key_insights(self, paper_summary: str, max_insights: int = 3) -> List[str]:
        """Extract key insights from paper summary."""
        prompt = f"""Extract {max_insights} key insights from this paper summary in bullet points:

{paper_summary[:500]}

Key insights:"""
        
        result = self._call_hf_api(prompt, max_tokens=200)
        
        if not result:
            # Fallback: extract sentences
            sentences = paper_summary.split('.')
            return [s.strip() for s in sentences[:max_insights] if s.strip()]
        
        # Parse bullet points
        insights = [line.strip() for line in result.split('\n') if line.strip().startswith('-')]
        return insights[:max_insights] if insights else [result]
    
    def generate_summary(self, papers_list: List[Dict]) -> str:
        """Generate summary of multiple papers."""
        if not papers_list:
            return "No papers provided."
        
        titles = [p.get('title', 'Unknown') for p in papers_list[:3]]
        titles_text = ', '.join(titles)
        
        prompt = f"""Summarize these {len(papers_list)} papers in a single sentence:
        
Papers: {titles_text}
{"..." if len(papers_list) > 3 else ""}

Summary:"""
        
        summary = self._call_hf_api(prompt, max_tokens=100)
        return summary if summary else f"Collection of {len(papers_list)} related papers"