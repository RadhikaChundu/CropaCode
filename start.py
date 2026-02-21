#!/usr/bin/env python3
"""
start.py — One-command startup for KrishiSahay
Usage: python start.py
"""

import os
import sys
import subprocess


def main():
    print("\n🌾 KrishiSahay — Startup Script")
    print("=" * 40)

    # Check .env
    if not os.path.exists(".env"):
        print("⚠️  .env not found — creating from template...")
        if os.path.exists(".env.example"):
            import shutil
            shutil.copy(".env.example", ".env")
            print("✅ .env created (DEMO_MODE=true — no IBM credentials needed)")
        else:
            print("❌ .env.example not found. Please create .env manually.")
            sys.exit(1)

    # Check FAISS index
    index_path = os.path.join("models", "faiss.index")
    if not os.path.exists(index_path):
        print("\n📦 Building FAISS index (first run only)...")
        result = subprocess.run([sys.executable, "build_index.py"], check=False)
        if result.returncode != 0:
            print("⚠️  FAISS build failed — running with keyword fallback")

    # Start server
    # NOTE: os.execvp is Unix-only; subprocess.run works cross-platform (including Windows)
    print("\n🚀 Starting KrishiSahay server...")
    print("📍 Open in browser: http://localhost:8000\n")
    subprocess.run([
        sys.executable, "-m", "uvicorn", "backend.main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload"
    ])


if __name__ == "__main__":
    main()
