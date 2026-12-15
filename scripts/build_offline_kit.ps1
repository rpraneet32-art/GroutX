# D9 step 1. Run ONLINE, on Windows with Python 3.12 (same as the demo laptop).
# Builds a wheel file for every library in the lock file into .\wheels (git-ignored).
# "pip wheel" also turns source-only packages into wheels, so nothing needs building offline.
$ErrorActionPreference = "Stop"
.\.venv\Scripts\python.exe -m pip wheel -r requirements-lock.txt --wheel-dir wheels `
    --extra-index-url https://download.pytorch.org/whl/cpu
Write-Host "Saved $((Get-ChildItem wheels).Count) files in .\wheels"
