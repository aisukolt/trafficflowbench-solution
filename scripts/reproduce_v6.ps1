param(
    [Parameter(Mandatory = $true)][string]$ReleaseRoot,
    [Parameter(Mandatory = $true)][string]$AssetRoot,
    [Parameter(Mandatory = $true)][string]$OutputRoot
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$baseline = Join-Path $OutputRoot 'public-v20'
$candidate = Join-Path $OutputRoot 'queue-v6'
$final = Join-Path $OutputRoot 'final-v6'

if (-not (Test-Path -LiteralPath $ReleaseRoot -PathType Container)) { throw "Missing release: $ReleaseRoot" }
if (-not (Test-Path -LiteralPath (Join-Path $AssetRoot 'manifest.json') -PathType Leaf)) { throw "Missing public asset manifest: $AssetRoot" }
if (Test-Path -LiteralPath $OutputRoot) { throw "Choose a new output directory: $OutputRoot" }

Push-Location $repo
try {
    & py -3.14 -B src/solution/run_public_v20.py --release-root $ReleaseRoot --asset-root $AssetRoot --artifact-root $baseline --stage all
    if ($LASTEXITCODE -ne 0) { throw 'Public V20 baseline failed' }
    & py -3.14 -B src/solution/queue_v6.py --release-root $ReleaseRoot --asset-root $AssetRoot --output $candidate
    if ($LASTEXITCODE -ne 0) { throw 'Queue V6 training failed' }
    & py -3.14 -B src/solution/build_queue_v6_submission.py --release-root $ReleaseRoot --asset-root $AssetRoot --baseline-root $baseline --candidate-root $candidate --output $final
    if ($LASTEXITCODE -ne 0) { throw 'V6 packaging failed' }
    Write-Output (Join-Path $final 'submission.csv')
} finally {
    Pop-Location
}
