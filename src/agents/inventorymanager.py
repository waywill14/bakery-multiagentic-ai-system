from langchain_core.messages import HumanMessage

class InventoryManager:
    def __init__(self, llm, tools):
        # On garde une version du modèle avec outils et une version normale pour la synthèse
        self.model_with_tools = llm.bind_tools(tools)
        self.model_raw = llm 
        self.tools_map = {tool.name: tool for tool in tools}

    def run(self, state):
        print("--- MANAGER AGENT: RESEARCH AND FINANCIAL SYNTHESIS ---")
        recipe = state.get('recipe_proposal', "")
        
        # 1. Call to trigger search
        search_prompt = f"Search for current market prices in Kenya (in KES) for the ingredients of this recipe: {recipe}. Look for brands like Amaize, Kabras, Brookside, etc."
        response = self.model_with_tools.invoke([HumanMessage(content=search_prompt)])
        
        search_context = ""
        
        # 2. Actual execution of tools if necessary
        if response.tool_calls:
            for tool_call in response.tool_calls:
                tool = self.tools_map[tool_call["name"]]
                # Retrieve raw text of search results
                search_context += str(tool.invoke(tool_call["args"]))
        else:
            search_context = "No web data found, use your general knowledge of Kenyan market prices."

        # 3. SECOND CALL: The synthesis itself
        # Use model_raw (without tools) to force report writing
        final_prompt = f"""You are Safiatou DIALLO, financial manager.
        Based on these search data: {search_context}
        
        Analyze the following recipe: {recipe}
        
        Draft your report strictly in the following format:
        - TOTAL EXPENSES PRICE: [Amount] KES
        - RECOMMENDED SELLING PRICE: [Amount] KES
        - ESTIMATED PROFIT: [Amount] KES
        - TARGET CUSTOMERS: [Description]
        - SALES LOCATIONS: [Description]

        Be direct and do not give any technical explanation."""

        final_response = self.model_raw.invoke([HumanMessage(content=final_prompt)])
        
        return {"financials": final_response.content}