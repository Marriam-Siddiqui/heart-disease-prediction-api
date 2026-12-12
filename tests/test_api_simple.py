import requests
import json

print("="*50)
print("🧪 PHASE 12: API TESTING")
print("="*50)

# Test patient (random data - adjust as needed)
patient = {
    "age": 58,
    "sex": 1,
    "cp": 0,
    "trestbps": 100,
    "chol": 248,
    "fbs": 0,
    "restecg": 1,
    "thalach": 122,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 0,
    "thal": 2
}

print("\n📤 Sending test request...")
print(json.dumps(patient, indent=2))

try:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=patient,
        timeout=5
    )
    
    print(f"\n📥 Response Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print("\n✅ API TEST PASSED!")
        print(f"   Disease Prediction: {data['disease_prediction']}")
        print(f"   Probability: {data['probability']}")
        print(f"   Confidence: {data['confidence']}")
    else:
        print(f"\n❌ API TEST FAILED")
        print(f"   Response: {response.text}")
        
except requests.exceptions.ConnectionError:
    print("\n❌ ERROR: API not running!")
    print("   Start with: python run.py")
except Exception as e:
    print(f"\n❌ ERROR: {e}")