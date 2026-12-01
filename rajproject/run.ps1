# Launch Hybrid RAG Studio (FastAPI + Streamlit)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "Starting Hybrid RAG Studio API on http://127.0.0.1:8000 ..."
$ApiProc = Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $Root -PassThru

try {
    Write-Host "Starting Hybrid RAG Studio UI on http://localhost:8501 ..."
    & $Python -m streamlit run app.py --server.port 8501
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force
    }
}
