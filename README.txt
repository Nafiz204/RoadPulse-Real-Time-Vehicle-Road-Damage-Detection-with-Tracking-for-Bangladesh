Vehicle Detection App (Standalone Package)
==========================================

1. First time on a new PC:
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt

2. Run the Web UI:
   Double-click run_app.bat (or run: .\.venv\Scripts\python.exe app.py)
   Open http://127.0.0.1:8000
   In "Detection Mode", select: Vehicles Only (17 BD Classes)

3. Run CLI / Benchmark:
   .\.venv\Scripts\python.exe track_vehicles.py --model int8 --source benchmark --bench-limit 20
   .\.venv\Scripts\python.exe track_vehicles.py --model int8 --source "path\to\video.mp4"
