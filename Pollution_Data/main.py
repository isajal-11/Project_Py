"""
main.py  -  VAYU  |  Air Quality Intelligence  |  Delhi
Run this file to launch the full dashboard.
Designed by Sajal
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.database import init_db
from core.fetcher import fetch_and_update
from gui.dashboard import build_dashboard

if __name__ == "__main__":
    print("=" * 55)
    print("  VAYU  |  Air Quality Intelligence  |  Delhi")
    print("=" * 55)
    print("[*] Initialising database...")
    init_db()
    print("[*] Fetching live AQI...")
    fetch_and_update()
    print("[*] Launching dashboard...")
    build_dashboard()