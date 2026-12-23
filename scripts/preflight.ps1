[CmdletBinding()]
param(
    [string]$ReleaseRoot = 'D:\TrafficFlowBench\release\kaggle_public',
    [string]$ArtifactRoot = 'D:\TrafficFlowBench\artifacts\competition-solution',
    [string]$Python = 'py',
    [string]$PythonVersion = '3.14'
)

$ErrorActionPreference = 'Stop'
$release = [System.IO.Path]::GetFullPath($ReleaseRoot)
$artifact = [System.IO.Path]::GetFullPath($ArtifactRoot)

$required = @(
    'config',
    'corridors',
    'task1',
    'task2',
    'task4',
    'sample_submission.csv',
    'submission_key.csv'
)

$missing = @($required | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path $release $_))
})
if ($missing.Count -gt 0) {
    throw "Release tidak lengkap. Hilang: $($missing -join ', ')"
}

$panels = @(Get-ChildItem -LiteralPath (Join-Path $release 'corridors') -Directory)
if ($panels.Count -ne 10) {
    throw "Jumlah panel salah: $($panels.Count), expected 10"
}

$pythonArgs = @()
if ([System.IO.Path]::GetFileNameWithoutExtension($Python) -eq 'py') {
    $pythonArgs += "-$PythonVersion"
}

& $Python @pythonArgs -c 'import numpy, pandas, pyarrow, scipy'
if ($LASTEXITCODE -ne 0) {
    throw 'Dependency Python gagal di-import. Jalankan installer requirements pada interpreter yang dipilih.'
}

[pscustomobject]@{
    ReleaseRoot = $release
    ArtifactRoot = $artifact
    Panels = $panels.Count
    SubmissionKey = Join-Path $release 'submission_key.csv'
    Status = 'ready'
}
