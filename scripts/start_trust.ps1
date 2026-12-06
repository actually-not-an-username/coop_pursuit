# Starts the trust experiments through Windows Task Scheduler, so they keep running after
# terminals / Claude sessions are closed. Also starts this folder's keep_fast.ps1 (Task Scheduler
# otherwise throttles the jobs to the E-cores).
#
#   powershell -ExecutionPolicy Bypass -File scripts\start_trust.ps1              # consensus, then oracle
#   powershell -ExecutionPolicy Bypass -File scripts\start_trust.ps1 consensus    # only consensus
#   powershell -ExecutionPolicy Bypass -File scripts\start_trust.ps1 oracle       # only oracle
#
# Restartable: run it again after a crash / reboot; finished seeds and sweeps are skipped.
# Progress:  scripts\progress.cmd   (or: python scripts\progress.py)
# Stop:      schtasks /End /TN ECE780_trust ; then stop leftover python main.py processes:
#            Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? CommandLine -match 'main.py' | % { Stop-Process -Id $_.ProcessId }
param([ValidateSet("sequence", "consensus", "oracle")][string]$Which = "sequence")

$here = Split-Path -Parent $PSScriptRoot                 # this experiment folder
$parent = Split-Path -Parent $here
$consensus = Join-Path $parent "trustconsensus-experiment"
$oracle = Join-Path $parent "trustv2-experiment"
$launcher = switch ($Which) {
    "sequence"  { Join-Path $consensus "scripts\launch_trust_sequence.cmd" }
    "consensus" { Join-Path $consensus "scripts\launch_rmio_seeds.cmd" }
    "oracle"    { Join-Path $oracle "scripts\launch_rmio_seeds.cmd" }
}
$running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
             Where-Object { $_.CommandLine -match 'main.py (train|sweep)' }).Count
if ($running -gt 0) { Write-Warning "$running main.py processes already running; they count toward the 16-job limit." }

$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$run = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"`"$launcher`"`""
Register-ScheduledTask -TaskName "ECE780_trust" -Action $run -Settings $settings -Force | Out-Null
$fast = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$here\scripts\keep_fast.ps1`""
Register-ScheduledTask -TaskName "ECE780_trust_fast" -Action $fast -Settings $settings -Force | Out-Null

Start-ScheduledTask -TaskName "ECE780_trust"
Start-Sleep -Seconds 20                                   # keep_fast exits if no launcher is running yet
Start-ScheduledTask -TaskName "ECE780_trust_fast"
Write-Host "Started '$Which' ($launcher)."
Write-Host "Progress: double-click scripts\progress.cmd, or: python scripts\progress.py"
