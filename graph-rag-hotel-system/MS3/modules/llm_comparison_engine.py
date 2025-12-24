import re
from collections import defaultdict


class ComparisonEngine:
    def __init__(self):
        self.results = defaultdict(list)

    @staticmethod
    def _extract_hotels_from_kg(kg_context):
        hotels = set()

        baseline = kg_context.get("baseline_results", [])
        for entry in baseline:
            for r in entry.get("results", []):
                name = r.get("hotel_name")
                if name:
                    hotels.add(name.strip())

        return hotels

    @staticmethod
    def _extract_candidate_hotels_from_output(llm_output: str):

        pattern = r"[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)+"

        candidates = set()
        for match in re.findall(pattern, llm_output):
            candidates.add(match.strip())

        return candidates

    def evaluate(self, model_name, kg_context, llm_output, runtime, tokens=None):
        kg_hotels = self._extract_hotels_from_kg(kg_context)
        llm_hotels = self._extract_candidate_hotels_from_output(llm_output)

        if kg_hotels:
            matched = kg_hotels & llm_hotels
            completeness = len(matched) / len(kg_hotels)
        else:
            completeness = 0.0

        hallucinations = max(0, len(llm_hotels - kg_hotels))

        format_ok = 1 if "-" in llm_output or "\n" in llm_output else 0

        qualitative = (
            "Clear and structured" if format_ok and completeness >= 0.66 else "Weak structure"
        )

        self.results[model_name].append(
            {
                "hallucinations": hallucinations,
                "completeness": completeness,
                "format_ok": format_ok,
                "runtime": runtime,
                "tokens": tokens,
                "qualitative": qualitative,
            }
        )

    def summary(self):
        print("\n=== MODEL COMPARISON SUMMARY ===\n")

        for model_name, entries in self.results.items():

            avg_halluc = sum(e["hallucinations"] for e in entries) / len(entries)
            avg_compl = sum(e["completeness"] for e in entries) / len(entries)
            avg_format = sum(e["format_ok"] for e in entries) / len(entries)
            avg_runtime = sum(e["runtime"] for e in entries) / len(entries)
            avg_tokens = (
                sum(e["tokens"] for e in entries if e["tokens"] is not None) / len(entries)
                if any(e["tokens"] is not None for e in entries)
                else None
            )

            qualitative = entries[-1]["qualitative"]

            print(f"Model: {model_name}")
            print(f"- Hallucinations (avg): {avg_halluc}")
            print(f"- Completeness Score (avg): {avg_compl}")
            print(f"- Format OK (avg): {avg_format}")
            print(f"- Runtime (sec, avg): {avg_runtime}")
            if avg_tokens is not None:
                print(f"- Tokens used (approx avg): {avg_tokens}")
            else:
                print(f"- Tokens used: N/A")
            print(f"- Qualitative: {qualitative}\n")
