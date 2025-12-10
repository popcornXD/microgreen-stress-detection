import streamlit as st
import pickle
import pandas as pd
import requests
import json

# Page configuration
st.set_page_config(
    page_title="Plant Health AI Assistant",
    page_icon="🌱",
    layout="wide"
)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        with open('plant_health_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('model_info.pkl', 'rb') as f:
            model_info = pickle.load(f)
        return model, model_info
    except FileNotFoundError:
        st.error("Model files not found! Please train the model first.")
        return None, None

model, model_info = load_model()

if model and model_info:
    feature_cols = model_info['feature_columns']
    classes = model_info['classes']

# Initialize session state for chat history
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'rf_result' not in st.session_state:
    st.session_state.rf_result = None

# Header
st.title("🌱 Microgreens Health AI Assistant")
st.markdown("*Powered by Random Forest + Llama 3.2*")
st.divider()

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This AI assistant helps you monitor and understand your **microgreens** health using:
    - **Random Forest ML Model** for health prediction
    - **Llama 3.2** for natural language explanations
    
    *Specialized for microgreens growing conditions*
    """)
    
    st.divider()
    
    if st.button("🔄 Clear Chat"):
        st.session_state.messages = []
        st.session_state.rf_result = None
        st.rerun()
    
    st.divider()
    
    st.header("🎯 Quick Actions")
    if st.button("📊 Analyze Microgreens Health", use_container_width=True):
        # Trigger analysis
        st.session_state.analyze_trigger = True
        st.rerun()


def fetchData():
    """Fetch sensor data (currently returns sample data)"""
    sample_data = {
        'Soil_Moisture': [42.5],
        'Ambient_Temperature': [26.8],
        'Soil_Temperature': [24.3],
        'Humidity': [58.5],
        'Light_Intensity': [720.0]
    }
    return pd.DataFrame(sample_data)


def run_random_forest(data):
    """Run Random Forest model on sensor data"""
    if model is None:
        return None
    
    prediction = model.predict(data)
    probabilities = model.predict_proba(data)
    
    result = {
        'prediction': prediction[0],
        'probabilities': {
            class_name: float(prob) 
            for class_name, prob in zip(classes, probabilities[0])
        },
        'sensor_data': data.to_dict('records')[0]
    }
    
    return result


def check_if_analysis_needed(user_message):
    """Check if user is asking for data analysis"""
    analysis_keywords = [
        'analyze', 'analyse', 'check', 'test', 'run', 'predict', 
        'health', 'status', 'data', 'sensor', 'reading', 'how is',
        'what is', 'show me', 'get data', 'fetch'
    ]
    user_lower = user_message.lower()
    return any(keyword in user_lower for keyword in analysis_keywords)


def talk_to_llama(user_message, rf_result=None, trigger_analysis=False):
    """Send message to Ollama Llama 3.2 model"""
    
    # Check if we need to run analysis first
    if trigger_analysis and not rf_result:
        # Fetch data and run analysis
        sensor_data = fetchData()
        rf_result = run_random_forest(sensor_data)
        st.session_state.rf_result = rf_result
    
    # Build the system prompt with strict anti-hallucination rules
    system_prompt = """You are a MICROGREENS health assistant. This system is SPECIFICALLY for monitoring microgreens only.

CRITICAL RULES - READ CAREFULLY:
1. ALL advice must be specific to MICROGREENS (not regular plants, vegetables, or houseplants)
2. ONLY reference the EXACT numbers provided below - do not make up or assume any values
3. The ONLY data you have access to is: Soil Moisture, Ambient Temperature, Soil Temperature, Humidity, Light Intensity
4. You do NOT have access to: pH, nitrogen, phosphorus, potassium, or any other measurements
5. If asked about data you don't have, say "I don't have that sensor data"
6. When discussing sensor values, quote the EXACT numbers given - do not round, estimate, or change them
7. Do not invent or assume any values not explicitly provided
8. Keep all responses focused on microgreens growing conditions and care
9. If asked about non-microgreens plants, politely redirect to microgreens"""

    if rf_result:
        prob_text = "\n".join([f"  • {k}: {v*100:.1f}%" for k, v in rf_result['probabilities'].items()])
        
        system_prompt += f"""

==================== MICROGREENS SENSOR DATA ====================
Model Prediction: {rf_result['prediction']}

Confidence Levels:
{prob_text}

EXACT SENSOR READINGS FOR THIS MICROGREENS SETUP:
- Soil Moisture: {rf_result['sensor_data']['Soil_Moisture']}%
- Ambient Temperature: {rf_result['sensor_data']['Ambient_Temperature']}°C
- Soil Temperature: {rf_result['sensor_data']['Soil_Temperature']}°C
- Humidity: {rf_result['sensor_data']['Humidity']}%
- Light Intensity: {rf_result['sensor_data']['Light_Intensity']} lux
=================================================================

REMEMBER: 
- This is a MICROGREENS growing system - tailor all advice to microgreens
- These are the ONLY 5 data points you have access to
- Quote these EXACT numbers when discussing the microgreens
- Do NOT mention pH, nutrients, or any other measurements
- Do NOT make up or change any values
- Focus on microgreens-specific growing conditions"""

    # Build messages from chat history
    messages = [{"role": "system", "content": system_prompt}]
    
    # Add conversation history
    for msg in st.session_state.messages:
        messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })
    
    # Add current message
    messages.append({"role": "user", "content": user_message})
    
    # Call Ollama API
    try:
        response = requests.post(
            'http://localhost:11434/api/chat',
            json={
                "model": "llama3.2",
                "messages": messages,
                "stream": False
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['message']['content'], rf_result
        else:
            return f"❌ Error: Ollama returned status code {response.status_code}", rf_result
            
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to Ollama. Make sure it's running with: `ollama serve`", rf_result
    except Exception as e:
        return f"❌ Error: {str(e)}", rf_result


# Check if analysis was triggered from sidebar
if 'analyze_trigger' in st.session_state and st.session_state.analyze_trigger:
    st.session_state.analyze_trigger = False
    
    with st.spinner("🔍 Analyzing plant health..."):
        # Fetch data
        sensor_data = fetchData()
        
        # Run Random Forest
        rf_result = run_random_forest(sensor_data)
        st.session_state.rf_result = rf_result
        
        if rf_result:
            # Get Llama's interpretation
            analysis_prompt = "Please analyze the Random Forest results and explain what they mean for these microgreens. Provide actionable advice specific to microgreens growing."
            llama_response, _ = talk_to_llama(analysis_prompt, rf_result=rf_result)
            
            # Add to chat history
            st.session_state.messages.append({
                "role": "user",
                "content": "📊 Analyze current microgreens health"
            })
            st.session_state.messages.append({
                "role": "assistant",
                "content": llama_response
            })


# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
if prompt := st.chat_input("Ask me anything about your microgreens health..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get AI response
    with st.chat_message("assistant"):
        # Check if analysis is needed
        needs_analysis = check_if_analysis_needed(prompt)
        
        if needs_analysis:
            with st.spinner("🔍 Fetching sensor data and running analysis..."):
                response, updated_rf_result = talk_to_llama(
                    prompt, 
                    rf_result=st.session_state.rf_result,
                    trigger_analysis=True
                )
                if updated_rf_result:
                    st.session_state.rf_result = updated_rf_result
        else:
            with st.spinner("Thinking..."):
                response, _ = talk_to_llama(prompt, rf_result=st.session_state.rf_result)
        
        st.markdown(response)
    
    # Add assistant response to chat
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()


# Status indicator in sidebar
with st.sidebar:
    st.divider()
    st.header("🔌 System Status")
    
    # Check Ollama connection
    try:
        test_response = requests.get('http://localhost:11434/api/tags', timeout=2)
        if test_response.status_code == 200:
            st.success("✅ Ollama Connected")
        else:
            st.error("⚠️ Ollama Issue")
    except:
        st.error("❌ Ollama Not Running")
        st.caption("Run: `ollama serve`")
    
    # Check model status
    if model:
        st.success("✅ RF Model Loaded")
    else:
        st.error("❌ RF Model Missing")
        st.caption("Train the model first")