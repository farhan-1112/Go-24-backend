$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Pattern = "google|googleapis|gstatic|maps\.google|vis\.gl|react-google-maps|VITE_GOOGLE|GOOGLE_MAPS|GOOGLE_GEOCODING|gmaps|gm_authFailure|GeocodeService|geocode_service|MapPicker|MYSURU_LANDMARKS"

$AllowPatterns = Get-Content (Join-Path $RootDir ".google-gate-allowlist") |
  Where-Object { $_ -and ($_ -notmatch "^\s*#") -and ($_ -match "\S") }

$ExcludeDirs = @("node_modules", ".git", "dist", ".cache", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache", "playwright-report", "test-results")
$ExcludeExt = @(".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff", ".woff2", ".ttf")

$Files = Get-ChildItem -Path $RootDir -Recurse -File | Where-Object {
  $full = $_.FullName.Replace("\", "/")
  $ext = $_.Extension.ToLowerInvariant()
  if ($ExcludeExt -contains $ext -or $_.Name -eq "package-lock.json") { return $false }
  foreach ($d in $ExcludeDirs) {
    if ($full -match "/$([regex]::Escape($d))(/|$)") { return $false }
  }
  return $true
}

$Violations = @()
foreach ($Match in ($Files | Select-String -Pattern $Pattern)) {
  $RelPath = $Match.Path.Substring($RootDir.Length + 1).Replace("\", "/")
  $Entry = "${RelPath}:$($Match.LineNumber): $($Match.Line.Trim())"
  $Allowed = $false
  foreach ($Allow in $AllowPatterns) {
    if ($Entry -match $Allow) {
      $Allowed = $true
      break
    }
  }
  if (-not $Allowed) {
    $Violations += $Entry
  }
}

if ($Violations.Count -gt 0) {
  Write-Error ("Unallowlisted Google/Maps references found:`n" + ($Violations -join "`n"))
  exit 1
}

Write-Host "OK: Zero unallowlisted Google or Google Maps references found." -ForegroundColor Green
