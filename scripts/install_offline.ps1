# D9 step 2. Run OFFLINE on the demo laptop, from the repo folder.
# Installs only from .\wheels; --no-index means pip never touches the internet.
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r requirements-lock.txt
Write-Host "Installed from .\wheels with no network."
