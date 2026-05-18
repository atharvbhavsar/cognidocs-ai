import os
import shutil
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def wipe_all():
    directories_to_wipe = [
        "chroma_db",
        "data/uploads",
        "data/page_images",
        "data/embed_images"
    ]
    
    for dir_path in directories_to_wipe:
        full_path = Path(dir_path)
        if full_path.exists():
            try:
                shutil.rmtree(full_path)
                logger.info(f"✅ Deleted: {dir_path}")
            except Exception as e:
                logger.error(f"❌ Failed to delete {dir_path}: {e}")
                
        # Recreate the directory so the app doesn't crash on next run
        full_path.mkdir(parents=True, exist_ok=True)

    print("\n🎉 All PDFs, chunks, and vector databases have been completely wiped!")
    print("Restart your FastAPI server (uvicorn main:app --reload) to start fresh.")

if __name__ == "__main__":
    wipe_all()
