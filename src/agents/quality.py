# agents/quality.py
from langchain_core.messages import HumanMessage

class QualityAgent:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state):
        proposal = state.get('recipe_proposal', "No recipe provided.")
        
        if not proposal or proposal == "I'm sorry, that information is not in this document.":
            return {"safety_report": "Analysis impossible: no valid recipe to examine."}

        prompt = f"""
        You are a food safety expert. 
        Analyze the Chef's proposal below and identify ALL potential allergens.
        
        CHEF'S PROPOSAL:
        {proposal}
        
        INSTRUCTION: List allergens in **BOLD AND UPPERCASE**. 
        If no allergens are present, say 'RAS'.
        """
        
        try:
            # Using a list of messages for better compatibility
            response = self.llm.invoke([HumanMessage(content=prompt)])
            
            # Ensure we return the text content
            return {"safety_report": response.content}
        except Exception as e:
            print(f"Error in QualityAgent: {e}")
            return {"safety_report": f"Error during analysis: {str(e)}"}