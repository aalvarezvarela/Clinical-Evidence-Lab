import json
from pathlib import Path
import re
from typing import Any
from difflib import SequenceMatcher


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        raise ValueError(
            f"Expected a JSON file path, but received a directory: {path}"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class RAGQueryBuilder:
    """
    Helper class to build different query strings from your JSON payload.

    - build_disease_query(): substituted drug + target condition + previous conditions
    - patient_record(...): returns only patient data (full or minimal)
    - candidate_classification_queries(...): list of queries for accepted/flagged candidates,
      including candidateName + deduped therapeuticCategories
    - candidate_decision_summary_sentences(...): returns dict with natural-language sentences
      summarizing accepted drugs and flagged drugs (+ failedAt reasons)
    """

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.params = (payload.get("responseMetadata") or {}).get("params") or {}
        self.patient = self.params.get("patient") or {}
        self.disease = self.target_condition()

    # -------------------------
    # Small formatting utilities
    # -------------------------
    @staticmethod
    def _fmt_list(items: list[Any]) -> str:
        items = [str(x).strip() for x in items if str(x).strip()]
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        return ", ".join(items[:-1]) + f", and {items[-1]}"

    @staticmethod
    def _normalize_text(s: str) -> str:
        return " ".join(s.lower().strip().split())

   
    @staticmethod
    def _clean_category(category: str) -> str:
     # Remove anything inside parentheses, including the parentheses
        category = re.sub(r"\s*\([^)]*\)", "", category)
        # Normalize whitespace
        return category.strip()
    
    @classmethod
    def _similarity(cls, a: str, b: str) -> float:
        return SequenceMatcher(None, cls._normalize_text(a), cls._normalize_text(b)).ratio()
    
    @classmethod
    def _dedupe_near(
        cls,
        items: list[str],
        *,
        similarity_threshold: float = 0.95,
    ) -> list[str]:
        kept: list[str] = []
        seen_exact: set[str] = set()

        for raw in items or []:
            s = str(raw).strip()
            if not s:
                continue

            norm = cls._normalize_text(s)
            if norm in seen_exact:
                continue

            is_near_dup = any(cls._similarity(s, k) >= similarity_threshold for k in kept)
            if is_near_dup:
                continue

            kept.append(s)
            seen_exact.add(norm)

        return kept

    @classmethod
    def _fmt_labs(cls, labs: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for lab in labs or []:
            name = str(lab.get("lab", "")).strip()
            value = str(lab.get("value", "")).strip()
            unit = str(lab.get("unit", "")).strip()
            direction = str(lab.get("direction", "")).strip()
            search_term = str(lab.get("searchTerm", "")).strip()

            if not (name and value):
                continue

            s = f"{name} {value}"
            if unit:
                s += f" {unit}"
            if direction:
                s += f" ({direction})"
            if search_term:
                s += f" ({search_term})"

            parts.append(s)

        return cls._fmt_list(parts)

    # -------------------------
    # Accessors (reused by methods)
    # -------------------------
    def drug_name(self) -> str:
        return str(self.params.get("drugName", "")).strip()

    def target_condition(self) -> str:
        return self._fmt_list(self.params.get("targetCondition") or [])

    def previous_conditions(self) -> str:
        return self._fmt_list(self.patient.get("conditions") or [])

    # -------------------------
    # Public API
    # -------------------------
    def patient_record(self, *, minimal: bool = False) -> str:
        prev_conditions_str = self.previous_conditions()
        if minimal:
            return f"Previous conditions: {prev_conditions_str}." if prev_conditions_str else ""

        sex = str(self.patient.get("sex", "")).strip()
        age = str(self.patient.get("age", "")).strip()
        country = str(self.patient.get("country", "")).strip()

        allergies_str = self._fmt_list(self.patient.get("allergies") or [])
        medications_str = self._fmt_list(self.patient.get("medications") or [])
        route_restrictions_str = self._fmt_list(self.patient.get("routeRestrictions") or [])
        labs_str = self._fmt_labs(self.patient.get("labValues") or [])

        bits: list[str] = []

        demo_parts: list[str] = []
        if age:
            demo_parts.append(f"age {age}")
        if sex:
            demo_parts.append(sex.lower())
        if country:
            demo_parts.append(f"in {country}")
        if demo_parts:
            bits.append("Demographics: " + ", ".join(demo_parts) + ".")

        if prev_conditions_str:
            bits.append(f"Previous conditions: {prev_conditions_str}.")

        if medications_str:
            bits.append(f"Current medications: {medications_str}.")

        if allergies_str:
            bits.append(f"Allergies: {allergies_str}.")

        if route_restrictions_str:
            bits.append(f"Route restrictions: {route_restrictions_str}.")

        if labs_str:
            bits.append(f"Relevant labs: {labs_str}.")

        return " ".join(bits).strip()

    def build_disease_query(self, include_prev: bool = True) -> str:
        drug = self.drug_name()
        tgt = self.target_condition()
        prev = self.previous_conditions()

        bits: list[str] = []
        if drug and tgt:
            bits.append(f"Substitution of {drug} for treatment of {tgt}.")
        elif drug:
            bits.append(f"Drug substitution involving {drug}.")
        elif tgt:
            bits.append(f"Treatment substitution for {tgt}.")

        if include_prev and prev:
            bits.append(f"Previous conditions: {prev}.")

        return " ".join(bits).strip()

    def candidate_classification_queries(
        self,
        *,
        include_accepted: bool = True,
        include_flagged: bool = True,
        similarity_threshold: float = 0.95,
        candidates_per_query: int = 6,
        categories_per_query: int = 15,
    ) -> list[str]:
        """
        Create batched queries for candidate drugs to minimize total number of queries.
        
        For each group (accepted/flagged):
        1. Batch candidate names (candidates_per_query at a time)
        2. Batch therapeutic categories (categories_per_query at a time), deduplicated across all candidates
        
        Args:
            include_accepted: Include accepted candidates
            include_flagged: Include flagged candidates
            similarity_threshold: Threshold for deduplicating similar categories
            candidates_per_query: Number of candidate names per query batch
            categories_per_query: Number of therapeutic categories per query batch
            
        Returns:
            List of query strings with batched information
        """
        candidates_block = self.payload.get("candidates") or {}
        queries: list[str] = []
        
        # Process accepted and flagged separately
        for group_name, include_group in [("accepted", include_accepted), ("flagged", include_flagged)]:
            if not include_group:
                continue
                
            candidates = candidates_block.get(group_name) or []
            
            # Collect candidate names
            candidate_names: list[str] = []
            all_categories: list[str] = []
            
            for c in candidates:
                candidate_name = str(c.get("candidateName", "")).strip()
                if candidate_name:
                    candidate_names.append(candidate_name)
                
                # Collect therapeutic categories
                discovery = c.get("discoveryJourney") or {}
                what_is_this = discovery.get("whatIsThis") or {}
                categories = what_is_this.get("therapeuticCategories") or []
                categories_clean = [self._clean_category(str(x)) for x in categories if str(x).strip()]
                all_categories.extend(categories_clean)
            
            # Deduplicate candidate names
            candidate_names = list(dict.fromkeys(candidate_names))
            
            # Deduplicate categories across all candidates
            categories_deduped = self._dedupe_near(
                all_categories,
                similarity_threshold=similarity_threshold,
            )
            
            # Create batched queries for candidate names
            for i in range(0, len(candidate_names), candidates_per_query):
                batch = candidate_names[i:i + candidates_per_query]
                batch_str = ", ".join(batch)
                queries.append(f"Treatment with {batch_str} for {self.disease}.")
            
            # Create batched queries for therapeutic categories
            for i in range(0, len(categories_deduped), categories_per_query):
                batch = categories_deduped[i:i + categories_per_query]
                batch_str = ", ".join(batch)
                queries.append(
                    f"Clinical guideline recommendations for the treatment of {self.disease} "
                    f"involving the following drug classes: {batch_str}."
                )
                        
        return queries

    def candidate_decision_summary_sentences(self) -> dict[str, str]:
        """
        Returns ONLY the information needed for an LLM to evaluate this module's output:
          - accepted drugs (as a natural-language sentence)
          - flagged drugs with the reason(s) they were flagged (failedAt)

        Output format:
          {
            "accepted": "<sentence>",
            "flagged": "<sentence>"
          }

        Notes:
        - Starts from the entire payload (self.payload), not self.params.
        - Uses candidates.accepted and candidates.flagged.
        """
        candidates_block = self.payload.get("candidates") or {}
        accepted = candidates_block.get("accepted") or []
        flagged = candidates_block.get("flagged") or []

        accepted_names: list[str] = []
        for c in accepted:
            name = str(c.get("candidateName", "")).strip()
            if name:
                accepted_names.append(name)

        flagged_bits: list[str] = []
        for c in flagged:
            name = str(c.get("candidateName", "")).strip()
            if not name:
                continue
            failed_at = c.get("failedAt") or []
            reasons = [str(x).strip() for x in failed_at if str(x).strip()]
            if reasons:
                flagged_bits.append(f"{name} (flagged because: {self._fmt_list(reasons)})")
            else:
                flagged_bits.append(f"{name} (flagged; no reason provided)")

        # Deduplicate accepted names while preserving order
        seen_acc: set[str] = set()
        accepted_unique: list[str] = []
        for n in accepted_names:
            key = self._normalize_text(n)
            if key in seen_acc:
                continue
            accepted_unique.append(n)
            seen_acc.add(key)

        # Deduplicate flagged entries by candidate name (keep first)
        seen_flag: set[str] = set()
        flagged_unique: list[str] = []
        for item in flagged_bits:
            # candidate name is before first " ("
            name_part = item.split(" (", 1)[0]
            key = self._normalize_text(name_part)
            if key in seen_flag:
                continue
            flagged_unique.append(item)
            seen_flag.add(key)

        # Format accepted drugs with newlines and dashes
        if accepted_unique:
            accepted_lines = "\n".join(f"- {name}" for name in accepted_unique)
            accepted_sentence = f"Accepted candidate drugs:\n{accepted_lines}"
        else:
            accepted_sentence = "Accepted candidate drugs: None."

        # Format flagged drugs with newlines and dashes
        if flagged_unique:
            flagged_lines = "\n".join(f"- {item}" for item in flagged_unique)
            flagged_sentence = f"Flagged candidate drugs:\n{flagged_lines}"
        else:
            flagged_sentence = "Flagged candidate drugs: None."

        return {"accepted": accepted_sentence, "flagged": flagged_sentence}
