#!/usr/bin/env python3
import os

doc_id = "11485efd-944b-4620-ab5f-69ef9d67961f"
page_number = 1
PAGE_IMAGE_DIR = "./data/page_images"

page_image_file = f"page_{page_number:04d}.png"
page_image_path = os.path.join(PAGE_IMAGE_DIR, doc_id, page_image_file)

print(f"Looking for: {page_image_path}")
print(f"Absolute: {os.path.abspath(page_image_path)}")
print(f"Exists: {os.path.exists(page_image_path)}")

# Also check with full path 
full_path = os.path.abspath(page_image_path)
print(f"Exists (full): {os.path.exists(full_path)}")
