Blur Detection (Image Quality Checker) - FIXED ZIP
=================================================

Problem fixed:
ImportError: cannot import name 'ft2font' from partially initialized module 'matplotlib'

Reason:
Your old app imported matplotlib directly at startup. On Python 3.14 or a broken
matplotlib install, that crashes the full app.

Fix in this ZIP:
- app.py does NOT import matplotlib at startup.
- Matplotlib is optional and safe-fallback.
- Main blur checker works with Flask + OpenCV + NumPy + SQLite + Pandas.
- JavaScript canvas chart is included, so chart works even without matplotlib.

VS Code Run Steps
-----------------
1) Extract ZIP
2) Open this folder in VS Code
3) Open terminal in VS Code
4) Run these commands:

python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py

Open in browser:
http://127.0.0.1:5000

Desktop mode:
python app.py --desktop

If old matplotlib still gives problem:
--------------------------------------
Use this app.py only. It will run without matplotlib.
Optional cleanup command:

pip uninstall matplotlib -y
pip install -r requirements.txt
python app.py

Files:
------
app.py            single code file with Python + HTML + CSS + JavaScript
requirements.txt  packages
run.bat           double-click run helper for Windows
