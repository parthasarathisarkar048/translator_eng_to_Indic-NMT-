param(
    [int]$Port = 8013
)

$venvUvicorn = Join-Path $PSScriptRoot "venv\Scripts\uvicorn.exe"
if (!(Test-Path $venvUvicorn)) {
    Write-Error "Could not find venv at $venvUvicorn. Create the venv and install deps first."
    exit 1
}

& $venvUvicorn app:app --reload --port $Port
