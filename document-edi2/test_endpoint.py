#!/usr/bin/env python3
import requests

url = "http://localhost:8000/document/11485efd-944b-4620-ab5f-69ef9d67961f/page/1?user_id=default_user"
print(f"Testing URL: {url}")

try:
    response = requests.head(url)
    print(f"Status: {response.status_code}")
    print(f"Headers: {dict(response.headers)}")
except Exception as e:
    print(f"Error: {e}")
