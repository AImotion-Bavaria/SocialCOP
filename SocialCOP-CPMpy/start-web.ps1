param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [switch]$NoBrowser
)

$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Create the project .venv and install dependencies as described in README.md first.'
}

$previousProvider = $env:LLM_PROVIDER
$serverArguments = @('-m', 'socialcop_web.server', '--host', '127.0.0.1', '--port', "$Port")
if ($NoBrowser) { $serverArguments += '--no-browser' }
Push-Location $PSScriptRoot
try {
    $env:LLM_PROVIDER = 'ollama'
    & $projectPython @serverArguments
} finally {
    $env:LLM_PROVIDER = $previousProvider
    Pop-Location
}
