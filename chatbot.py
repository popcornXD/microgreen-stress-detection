import pickle
import pandas as pd
import requests
import json

# Load the trained model
with open('plant_health_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load model info
with open('model_info.pkl', 'rb') as f:
    model_info = pickle.load(f)

feature_cols = model_info['feature_columns']
classes = model_info['classes']

print("="*70)
print("PLANT HEALTH AI ASSISTANT")
print("="*70)
print("Powered by Random Forest + Llama 3.2")
print(f"Model loaded: {len(feature_cols)} features, {len(classes)} classes")
print("="*70)


def fetchData():
    """
    Simulates fetching sensor data from plants.
    In production, this would connect to actual sensors/database.
    For now, returns sample data.
    """
    # Example sensor readings
    sample_data = {
        'Soil_Moisture': [42.5],
        'Ambient_Temperature': [26.8],
        'Soil_Temperature': [24.3],
        'Humidity': [58.5],
        'Light_Intensity': [720.0]
    }
    
    print("\n[Fetching sensor data...]")
    print(f"Soil Moisture: {sample_data['Soil_Moisture'][0]}%")
    print(f"Ambient Temperature: {sample_data['Ambient_Temperature'][0]}°C")
    print(f"Soil Temperature: {sample_data['Soil_Temperature'][0]}°C")
    print(f"Humidity: {sample_data['Humidity'][0]}%")
    print(f"Light Intensity: {sample_data['Light_Intensity'][0]} lux")
    
    return pd.DataFrame(sample_data)


def run_random_forest(data):
    """
    Runs the Random Forest model on the sensor data.
    Returns prediction and probabilities.
    """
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


def talk_to_llama(user_message, rf_result=None, conversation_history=[]):
    """
    Sends message to Ollama Llama 3.2 model.
    """
    # Build the system prompt
    system_prompt = """this application is extremely specific for microgreens, all your answers should be in the context of microgreeens.
    You are a helpful plant health assistant. You analyze sensor data and Random Forest model predictions to help users understand their plant's health.

When given Random Forest results, explain them in simple, actionable terms. Help users understand:
- What the prediction means for their plant
- Which sensor readings are concerning or healthy
- What actions they should take
- Answer any follow-up questions about plant care

stick to data given to you, do not hallucinate or talk about any other metrics other than the sensors available to you.

Be friendly, clear, and practical in your advice."""

    if rf_result:
        system_prompt += f"""

CURRENT ANALYSIS:
- Prediction: {rf_result['prediction']}
- Confidence levels:
{chr(10).join(f"  • {k}: {v*100:.1f}%" for k, v in rf_result['probabilities'].items())}
- Sensor readings:
  • Soil Moisture: {rf_result['sensor_data']['Soil_Moisture']}%
  • Ambient Temperature: {rf_result['sensor_data']['Ambient_Temperature']}°C
  • Soil Temperature: {rf_result['sensor_data']['Soil_Temperature']}°C
  • Humidity: {rf_result['sensor_data']['Humidity']}%
  • Light Intensity: {rf_result['sensor_data']['Light_Intensity']} lux

Use this information to provide helpful insights."""

    # Build messages
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_message})
    
    # Call Ollama API
    try:
        response = requests.post(
            'http://localhost:11434/api/chat',
            json={
                "model": "deepseek-r1:8b",
                "messages": messages,
                "stream": False
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            assistant_message = result['message']['content']
            return assistant_message
        else:
            return f"Error: Ollama returned status code {response.status_code}"
            
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Make sure it's running (ollama serve)"
    except Exception as e:
        return f"Error communicating with Llama: {str(e)}"


def main():
    """
    Main chatbot loop
    """
    conversation_history = []
    rf_result = None
    
    print("\nCommands:")
    print("  'analyze' - Run Random Forest analysis on sensor data")
    print("  'quit' or 'exit' - Exit the chatbot")
    print("  Or just chat normally!\n")
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if not user_input:
            continue
            
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nAssistant: Goodbye! Take care of your plants! 🌱")
            break
        
        if user_input.lower() == 'analyze':
            print("\n[Running analysis...]")
            # Fetch sensor data
            sensor_data = fetchData()
            
            # Run Random Forest
            rf_result = run_random_forest(sensor_data)
            
            print(f"\n[Random Forest Prediction: {rf_result['prediction']}]")
            print("[Asking Llama to interpret...]")
            
            # Ask Llama to explain the results
            llama_response = talk_to_llama(
                "Please analyze the Random Forest results and explain what they mean for this plant's health. Provide actionable advice.",
                rf_result=rf_result,
                conversation_history=conversation_history
            )
            
            print(f"\nAssistant: {llama_response}")
            
            # Add to conversation history
            conversation_history.append({
                "role": "user", 
                "content": "Analyze the current sensor data"
            })
            conversation_history.append({
                "role": "assistant", 
                "content": llama_response
            })
            
        else:
            # Normal chat
            llama_response = talk_to_llama(
                user_input,
                rf_result=rf_result,
                conversation_history=conversation_history
            )
            
            print(f"\nAssistant: {llama_response}")
            
            # Add to conversation history
            conversation_history.append({
                "role": "user", 
                "content": user_input
            })
            conversation_history.append({
                "role": "assistant", 
                "content": llama_response
            })
        
        # Keep conversation history manageable (last 10 exchanges)
        if len(conversation_history) > 20:
            conversation_history = conversation_history[-20:]


if __name__ == "__main__":
    # Quick test of Ollama connection
    print("\nTesting Ollama connection...")
    try:
        test_response = requests.get('http://localhost:11434/api/tags', timeout=5)
        if test_response.status_code == 200:
            print("✓ Ollama is running!")
        else:
            print("⚠ Ollama might not be running properly")
    except:
        print("⚠ Cannot connect to Ollama. Make sure to run: ollama serve")
        print("And ensure llama3.2 is installed: ollama pull llama3.2")
    
    print("\nStarting chatbot...")
    main()