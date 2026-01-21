from typing import TypedDict, List

class BakeryState(TypedDict):
    question: str
    context: str        # Text extracted from RAG
    recipe_proposal: str # Chef's response
    financials: str      # Manager's analysis
    safety_report: str    # Allergen report