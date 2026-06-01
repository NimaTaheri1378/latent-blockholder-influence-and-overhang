param(
    [string]$RemoteSubdir = "artifacts"
)

$ErrorActionPreference = "Stop"
$LocalRoot = (Resolve-Path "$PSScriptRoot\..").Path
$RemoteHost = "nt612@amarel.rutgers.edu"
$Key = "$env:USERPROFILE\.ssh\id_ed25519_amarel_codex"
$RemoteRoot = "/scratch/nt612/Github/Latent Blockholder Influence and Overhang"

$dest = Join-Path $LocalRoot $RemoteSubdir
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$remoteSource = "${RemoteHost}:`"$RemoteRoot/$RemoteSubdir/*`""
scp -i $Key -r $remoteSource "$dest\"
