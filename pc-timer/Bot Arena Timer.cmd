@echo off
title Bot Arena Timer
set "SELF=%~f0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=[IO.File]::ReadAllText($env:SELF); Invoke-Expression $s.Substring($s.IndexOf('#PS-'+'START'))"
echo.
pause
exit /b

#PS-START
$ErrorActionPreference = 'Stop'
$repo = 'ninjasam111411/bot-arena'
$task = 'Bot Arena Timer'
$dir  = Join-Path $env:LOCALAPPDATA 'BotArenaTimer'

function Find-Gh {
    $c = Get-Command gh -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in @("$env:ProgramFiles\GitHub CLI\gh.exe", "$env:LOCALAPPDATA\Programs\GitHub CLI\gh.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# The small script Windows runs every 5 minutes. It asks GitHub to do a check, then closes.
$poke = @'
$ErrorActionPreference = 'Continue'
$et  = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, 'Eastern Standard Time')
$t   = $et.Hour * 100 + $et.Minute
$weekday = $et.DayOfWeek -notin 'Saturday', 'Sunday'
$go  = ($weekday -and $t -ge 700 -and $t -lt 1615) -or ($t -ge 1430 -and $t -lt 2330 -and $et.Minute -lt 5)
if (-not $go -and -not $env:BOT_ARENA_TEST) { exit 0 }
$out  = & '__GH__' workflow run tick.yml --repo __REPO__ --ref main 2>&1 | Out-String
$code = $LASTEXITCODE
$word = if ($code -eq 0) { 'OK' } else { 'FAILED' }
Set-Content -Path (Join-Path $PSScriptRoot 'last-check.txt') -Value "$($et.ToString('yyyy-MM-dd HH:mm')) ET  $word  $($out.Trim())"
exit $code
'@

try {
    if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {
        Write-Host 'The Bot Arena timer is already on.'
        if (Test-Path "$dir\last-check.txt") { Write-Host "Last check: $(Get-Content "$dir\last-check.txt" -Raw)" }
        if ((Read-Host 'Type OFF to remove it, or press Enter to set it up again') -eq 'OFF') {
            Unregister-ScheduledTask -TaskName $task -Confirm:$false
            Remove-Item $dir -Recurse -Force -ErrorAction SilentlyContinue
            Write-Host 'Removed. Nothing is running on this computer any more.'
            return
        }
    }

    $gh = Find-Gh
    if (-not $gh) {
        Write-Host "Step 1 of 3: installing GitHub's official command tool..."
        winget install --id GitHub.cli -e --source winget --accept-source-agreements --accept-package-agreements
        $gh = Find-Gh
        if (-not $gh) { throw 'GitHub CLI did not install. Get it from https://cli.github.com and run this file again.' }
    } else { Write-Host 'Step 1 of 3: GitHub tool found.' }

    $ErrorActionPreference = 'Continue'
    & $gh auth status --hostname github.com *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Step 2 of 3: sign in to GitHub. Copy the code shown here into the page that opens.'
        & $gh auth login --hostname github.com --git-protocol https --web
        if ($LASTEXITCODE -ne 0) { throw 'GitHub sign-in did not finish. Run this file again.' }
    } else { Write-Host 'Step 2 of 3: already signed in to GitHub.' }
    $ErrorActionPreference = 'Stop'

    New-Item -ItemType Directory -Force $dir | Out-Null
    $poke.Replace('__GH__', $gh.Replace("'", "''")).Replace('__REPO__', $repo) | Set-Content "$dir\poke.ps1" -Encoding UTF8

    Write-Host 'Step 3 of 3: testing it with one real check...'
    $env:BOT_ARENA_TEST = '1'
    powershell -NoProfile -ExecutionPolicy Bypass -File "$dir\poke.ps1"
    $ok = $LASTEXITCODE -eq 0
    $env:BOT_ARENA_TEST = $null
    if (-not $ok) { throw "GitHub said no: $(Get-Content "$dir\last-check.txt" -Raw)Check that you signed in as ninjasam111411." }

    $action   = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\conhost.exe" -Argument "--headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$dir\poke.ps1`""
    $trigger  = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes 5)
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 2)
    Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Host ''
    Write-Host 'DONE. The timer is on. You can close this window and delete this file.' -ForegroundColor Green
    Write-Host 'To turn it off later, run this file again and type OFF.'
} catch {
    Write-Host ''
    Write-Host "It did not finish: $($_.Exception.Message)" -ForegroundColor Red
}
