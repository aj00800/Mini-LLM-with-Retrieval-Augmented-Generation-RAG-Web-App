"""
Test script for RAG System API

Run this script to test all API endpoints automatically.
Make sure the server is running first: python main.py
"""

import requests
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_rag_system():
    """Test all RAG system endpoints"""
    
    print("=" * 60)
    print("RAG SYSTEM API TEST")
    print("=" * 60)
    
    # 1. Login as admin
    print("\n1. Testing Admin Login...")
    login_response = requests.post(
        f"{BASE_URL}/login",
        json={"username": "alice", "password": "admin123"}
    )
    
    if login_response.status_code == 200:
        token = login_response.json()["access_token"]
        print("✓ Admin login successful!")
        print(f"   Token: {token[:30]}...")
    else:
        print("✗ Admin login failed!")
        print(f"   Response: {login_response.text}")
        return
    
    headers = {"Authorization": f"Bearer {token}"}
    
    # 2. Check health
    print("\n2. Testing Health Check...")
    health_response = requests.get(f"{BASE_URL}/health")
    if health_response.status_code == 200:
        health_data = health_response.json()
        print("✓ Health check successful!")
        print(f"   Status: {health_data['status']}")
        print(f"   Components: {health_data['components']}")
    else:
        print("✗ Health check failed!")
    
    # 3. Create and upload a test document
    print("\n3. Testing Document Upload...")
    test_file_path = Path("test_sample.txt")
    
    # Create a test document
    test_content = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is the simulation of human intelligence by machines.
    Machine Learning (ML) is a subset of AI that enables systems to learn from data.
    
    Key concepts in AI:
    1. Neural Networks - Computing systems inspired by biological neural networks
    2. Deep Learning - ML technique using multiple layers of neural networks
    3. Natural Language Processing - Enables computers to understand human language
    4. Computer Vision - Enables computers to derive information from images
    
    Applications of AI:
    - Healthcare: Disease diagnosis and drug discovery
    - Finance: Fraud detection and algorithmic trading
    - Transportation: Autonomous vehicles
    - Customer Service: Chatbots and virtual assistants
    
    The field of AI is rapidly evolving and transforming various industries.
    """
    
    with open(test_file_path, "w", encoding="utf-8") as f:
        f.write(test_content)
    
    print(f"   Created test file: {test_file_path}")
    
    # Upload the document
    with open(test_file_path, "rb") as f:
        upload_response = requests.post(
            f"{BASE_URL}/upload",
            headers=headers,
            files={"file": ("test_sample.txt", f, "text/plain")}
        )
    
    if upload_response.status_code == 200:
        upload_data = upload_response.json()
        print("✓ Document upload successful!")
        print(f"   Status: {upload_data['status']}")
        print(f"   Message: {upload_data['message']}")
        print(f"   Chunks: {upload_data['chunks_count']}")
    else:
        print("✗ Document upload failed!")
        print(f"   Response: {upload_response.text}")
    
    # 4. Query the system
    print("\n4. Testing Query Endpoint...")
    
    test_questions = [
        "What is Artificial Intelligence?",
        "What are the key concepts in AI?",
        "What are some applications of AI?",
        "Tell me about Machine Learning"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n   Question {i}: {question}")
        query_response = requests.post(
            f"{BASE_URL}/query",
            headers=headers,
            json={"question": question}
        )
        
        if query_response.status_code == 200:
            result = query_response.json()
            print(f"   ✓ Query successful!")
            print(f"   Answer: {result['answer'][:150]}...")
            print(f"   Sources: {len(result['sources'])} chunks retrieved")
        else:
            print(f"   ✗ Query failed: {query_response.text}")
    
    # 5. List documents (admin only)
    print("\n5. Testing Document List (Admin)...")
    list_response = requests.get(
        f"{BASE_URL}/documents",
        headers=headers
    )
    
    if list_response.status_code == 200:
        documents = list_response.json()["documents"]
        print(f"✓ Document list retrieved!")
        print(f"   Total documents: {len(documents)}")
        for doc in documents:
            print(f"   - {doc['name']} ({doc['size']} bytes)")
    else:
        print("✗ Document list failed!")
    
    # 6. Test as regular user
    print("\n6. Testing Regular User Access...")
    user_login = requests.post(
        f"{BASE_URL}/login",
        json={"username": "bob", "password": "user123"}
    )
    
    if user_login.status_code == 200:
        user_token = user_login.json()["access_token"]
        user_headers = {"Authorization": f"Bearer {user_token}"}
        print("✓ User login successful!")
        
        # User can query
        user_query = requests.post(
            f"{BASE_URL}/query",
            headers=user_headers,
            json={"question": "What is AI?"}
        )
        
        if user_query.status_code == 200:
            print("✓ User can query the system")
        else:
            print("✗ User query failed")
        
        # User cannot upload (should get 403)
        with open(test_file_path, "rb") as f:
            user_upload = requests.post(
                f"{BASE_URL}/upload",
                headers=user_headers,
                files={"file": ("test.txt", f, "text/plain")}
            )
        
        if user_upload.status_code == 403:
            print("✓ User upload correctly blocked (403 Forbidden)")
        else:
            print(f"✗ User upload not properly restricted: {user_upload.status_code}")
        
        # User cannot list documents
        user_list = requests.get(
            f"{BASE_URL}/documents",
            headers=user_headers
        )
        
        if user_list.status_code == 403:
            print("✓ User document list correctly blocked (403 Forbidden)")
        else:
            print(f"✗ User document list not properly restricted: {user_list.status_code}")
    
    # 7. Test authentication
    print("\n7. Testing Authentication...")
    
    # Test invalid credentials
    invalid_login = requests.post(
        f"{BASE_URL}/login",
        json={"username": "invalid", "password": "wrong"}
    )
    
    if invalid_login.status_code == 401:
        print("✓ Invalid credentials correctly rejected (401)")
    else:
        print(f"✗ Invalid credentials handling failed: {invalid_login.status_code}")
    
    # Test query without token
    no_auth_query = requests.post(
        f"{BASE_URL}/query",
        json={"question": "Test"}
    )
    
    if no_auth_query.status_code in [401, 422]:
        print("✓ Unauthorized access correctly blocked")
    else:
        print(f"✗ Unauthorized access not properly handled: {no_auth_query.status_code}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETED!")
    print("=" * 60)
    
    # Cleanup
    if test_file_path.exists():
        test_file_path.unlink()
        print("\nCleaned up test file")

if __name__ == "__main__":
    try:
        test_rag_system()
    except requests.exceptions.ConnectionError:
        print("\n✗ ERROR: Cannot connect to server!")
        print("   Make sure the server is running: python main.py")
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
