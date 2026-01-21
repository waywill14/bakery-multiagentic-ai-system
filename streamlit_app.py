
import os
import streamlit as st
import asyncio
from dotenv import load_dotenv

# Import our backend components
# Assuming these are in the python path or same directory
# We might need to adjust python path if src is not in path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from app import RAGAssistant, create_bakery_graph, load_documents

# Page configuration
st.set_page_config(
    page_title="BakeryAI - Multi-Agent System",
    page_icon="🥐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .result-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        border-left: 5px solid #ff4b4b;
    }
    .agent-header {
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 10px;
        font-size: 1.2em;
    }
    .cost-box {
        background-color: #e8f4f9;
        padding: 15px;
        border-radius: 5px;
        border: 1px solid #b3d9ea;
    }
    .safety-box {
        background-color: #fce8e6;
        padding: 15px;
        border-radius: 5px;
        border: 1px solid #f5c6cb;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'assistant' not in st.session_state:
    st.session_state.assistant = None
if 'workflow' not in st.session_state:
    st.session_state.workflow = None
if 'messages' not in st.session_state:
    st.session_state.messages = []

def initialize_system():
    with st.spinner("Initializing AI Agents and Knowledge Base..."):
        try:
            # Load environment variables
            load_dotenv()
            
            # Initialize assistant
            if not st.session_state.assistant:
                assistant = RAGAssistant()
                
                # Load documents
                sample_docs = load_documents(os.path.join(os.path.dirname(__file__), "data"))
                assistant.add_documents(sample_docs)
                
                st.session_state.assistant = assistant
            
            # Create workflow
            if not st.session_state.workflow:
                st.session_state.workflow = create_bakery_graph(st.session_state.assistant)
                
            return True
        except Exception as e:
            st.error(f"Initialization Error: {e}")
            return False

# Sidebar
with st.sidebar:
    st.image("https://img.freepik.com/premium-vector/bakery-logo-design_100735-12.jpg", width=150)
    st.title("BakeryAI Control")
    st.markdown("---")
    
    if st.button("🔄 Reset System", use_container_width=True):
        st.cache_resource.clear()
        st.session_state.assistant = None
        st.session_state.workflow = None
        st.session_state.messages = []
        st.rerun()
        
    st.markdown("### 🤖 Active Agents")
    st.success("👨‍🍳 Chef Agent (Recipes)")
    st.info("💰 Manager Agent (Costs)")
    st.warning("🔍 Quality Agent (Safety)")

# Main Content
st.title("🥐 BakeryAI: Intelligent Baking Assistant")
st.markdown("Ask for any recipe, and our team of AI agents will design it, cost it, and safety-check it for you.")

# Initialize system if needed
if not st.session_state.assistant:
    if initialize_system():
        st.toast("System Ready!", icon="✅")

# Chat Interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("How to make chocolate croissants?"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process with Workflow
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Container for agent updates
        status_container = st.status("Agents working...", expanded=True)
        
        try:
            initial_state = {"question": prompt}
            
            # Run the workflow
            # Note: app.stream returns an iterator, we iterate over it
            final_state = {}
            
            for output in st.session_state.workflow.stream(initial_state):
                for node_name, node_values in output.items():
                    final_state.update(node_values)
                    
                    # Update status
                    if node_name == "chef":
                        status_container.write("👨‍🍳 **Chef** has proposed a recipe.")
                    elif node_name == "manager":
                        status_container.write("💰 **Manager** has calculated costs.")
                    elif node_name == "quality":
                        status_container.write("🔍 **Quality** has checked for allergens.")
            
            status_container.update(label="Workflow Complete!", state="complete", expanded=False)
            
            # Display Final Report
            st.markdown("### 📋 Final Production Report")
            
            # Tabs for different sections
            tab1, tab2, tab3 = st.tabs(["📜 Recipe", "💸 Financials", "⚠️ Quality Check"])
            
            with tab1:
                st.markdown(final_state.get('recipe_proposal', 'No recipe generated.'))
            
            with tab2:
                st.markdown('<div class="cost-box">', unsafe_allow_html=True)
                st.markdown(final_state.get('financials', 'No financial data.'))
                st.markdown('</div>', unsafe_allow_html=True)
                
            with tab3:
                st.markdown('<div class="safety-box">', unsafe_allow_html=True)
                st.markdown(final_state.get('safety_report', 'No safety report.'))
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Append full result to history for reference (simplified)
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"**Recipe:** {final_state.get('recipe_proposal')[:100]}...\n\n(See full report above)"
            })
            
        except Exception as e:
            st.error(f"Error processing request: {e}")
