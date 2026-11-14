$ErrorActionPreference = "Stop"
$lock = "E:\smol\research\ablations\reject_noise.lock"
$py = "E:\smol\.venv\Scripts\python.exe"
$log = "E:\smol\research\ablations\reject_noise.log"
$err = "E:\smol\research\ablations\reject_noise.err"

# Kill any prior suite / benchmark processes for this experiment.
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
  $_.CommandLine -match "run_reject_and_noise|fixed_benchmark.py --candidate E:\\smol\\research\\ablations\\(fresh_noise|reject_promo)"
} | ForEach-Object {
  Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2

if (Test-Path $lock) { Remove-Item $lock -Force }
$pid | Out-Null
$proc = Start-Process -FilePath $py -ArgumentList @(
  "research/run_reject_and_noise.py", "--suite", "all"
) -WorkingDirectory "E:\smol" -RedirectStandardOutput $log -RedirectStandardError $err -PassThru
Set-Content -Path $lock -Value $proc.Id
Write-Output "launched pid=$($proc.Id)"
Start-Sleep -Seconds 8
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
  $_.CommandLine -match "run_reject_and_noise|fixed_benchmark.py --candidate E:\\smol\\research\\ablations\\(fresh_noise|reject_promo)"
} | ForEach-Object {
  Write-Output ("proc " + $_.ProcessId + " " + $_.CommandLine.Substring(0, [Math]::Min(120, $_.CommandLine.Length)))
}
Get-Content $log -Tail 8
