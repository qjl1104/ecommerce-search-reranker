@echo off
REM E-commerce Search Reranker Serving (Windows dev entry)
REM Assumes the conda env `pdd` is activated (or python is on PATH)

echo Starting E-commerce Search Reranker Serving...
echo ==============================================

set PYTHONPATH=%cd%

REM Single worker by default - reranker model is loaded per worker.
REM To scale, bump WORKERS env var; each one will load its own copy of the model.
if "%WORKERS%"=="" set WORKERS=1

echo Running uvicorn with %WORKERS% worker(s)...
python -m uvicorn src.serve.api:app --host 0.0.0.0 --port 8000 --workers %WORKERS%

pause
