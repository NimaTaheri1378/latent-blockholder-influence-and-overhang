param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("audit-schema","extract","enrich-edgar","fetch-fred","build-features","extract-event-daily","run-econ","run-ml","backtest","make-figures","make-dashboard","pipeline","scan-secrets")]
    [string]$Stage,

    [ValidateSet("smoke","full")]
    [string]$Mode = "smoke",

    [switch]$Force
)

$ErrorActionPreference = "Stop"

$LocalRoot = (Resolve-Path "$PSScriptRoot\..").Path
$RemoteHost = "nt612@amarel.rutgers.edu"
$Key = "$env:USERPROFILE\.ssh\id_ed25519_amarel_codex"
$RemoteRoot = "/scratch/nt612/Github/Latent Blockholder Influence and Overhang"
$JobId = "55316108"

if (!(Test-Path $Key)) {
    throw "Missing SSH key: $Key"
}

$probe = ssh -o BatchMode=yes -i $Key $RemoteHost "hostname; squeue -j $JobId -o '%i|%j|%P|%T|%R' --noheader"
Write-Host $probe
if ($probe -notmatch $JobId) {
    throw "Allocation $JobId is not visible on amarel.rutgers.edu. Stop before compute."
}

ssh -o BatchMode=yes -i $Key $RemoteHost "mkdir -p '$RemoteRoot'"

$exclude = @(
    "--exclude=.git/",
    "--exclude=.env",
    "--exclude=.env.*",
    "--exclude=data/raw/",
    "--exclude=data/interim/",
    "--exclude=data/processed/",
    "--exclude=logs/",
    "--exclude=artifacts/",
    "--exclude=__pycache__/",
    "--exclude=.pytest_cache/"
)

if (Get-Command rsync -ErrorAction SilentlyContinue) {
    $remoteTarget = "${RemoteHost}:`"$RemoteRoot/`""
    rsync -az --delete $exclude -e "ssh -i `"$Key`" -o BatchMode=yes" "$LocalRoot/" $remoteTarget
} else {
    $archive = Join-Path $env:TEMP "lbi_remote_stage.tgz"
    if (Test-Path $archive) {
        Remove-Item -LiteralPath $archive -Force
    }
    tar -czf $archive `
        -C $LocalRoot `
        "--exclude=.git" `
        "--exclude=.env" `
        "--exclude=.env.*" `
        "--exclude=data/raw" `
        "--exclude=data/interim" `
        "--exclude=data/processed" `
        "--exclude=logs" `
        "--exclude=artifacts" `
        "--exclude=__pycache__" `
        "--exclude=.pytest_cache" `
        .
    scp -i $Key $archive "${RemoteHost}:/tmp/lbi_remote_stage.tgz"
    ssh -o BatchMode=yes -i $Key $RemoteHost "cd '$RemoteRoot' && tar -xzf /tmp/lbi_remote_stage.tgz && rm -f /tmp/lbi_remote_stage.tgz"
    Remove-Item -LiteralPath $archive -Force
}

$forceArg = ""
if ($Force) { $forceArg = "--force" }

$cmd = @"
set -euo pipefail
cd '$RemoteRoot'
source ~/.bashrc >/dev/null 2>&1 || true
PY=`$HOME/.conda/envs/ml_core/bin/python
if [ ! -x "`$PY" ]; then PY=python; fi
srun --jobid=$JobId --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=180G --gres=gpu:1 --time=12:00:00 bash -lc "cd '$RemoteRoot' && export PYTHONPATH='$RemoteRoot/src' && `$PY -m lbi.cli $Stage --config configs/project.yml --mode $Mode $forceArg"
"@

ssh -tt -o BatchMode=yes -i $Key $RemoteHost $cmd
