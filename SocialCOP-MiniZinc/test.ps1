$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
$originalPath = $env:PATH
try {
    $portable = Join-Path $PSScriptRoot '../.tools/mzn/{app}'
    if (-not (Get-Command minizinc -ErrorAction SilentlyContinue) -and
        (Test-Path -LiteralPath (Join-Path $portable 'minizinc.exe'))) {
        $env:PATH = "$portable;$originalPath"
    }
    & $python -m unittest discover -s (Join-Path $PSScriptRoot 'test') -p '*_test.py' -v
    $result = $LASTEXITCODE
} finally {
    $env:PATH = $originalPath
}
exit $result
