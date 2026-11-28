# Night run 2026-11-27 (Goal 1): Windows-host sampler, one JSON line per sample on stdout (every 15 s).
# Per-process GPU engine utilization (all engine types, summed per pid, > 0.5 %), host CPU time, CPU performance
# (% of nominal clock; > 100 = boost), available memory. Our engine appears as the WSL VM worker process (vmwp).
$ErrorActionPreference = 'SilentlyContinue'
$ctrs = '\GPU Engine(*)\Utilization Percentage', '\Processor(_Total)\% Processor Time',
        '\Processor Information(_Total)\% Processor Performance', '\Memory\Available MBytes'
while ($true) {
  $s = Get-Counter -Counter $ctrs -SampleInterval 1 -MaxSamples 1
  $gpu = @{}
  foreach ($c in $s.CounterSamples) {
    if ($c.Path -like '*gpu engine*' -and $c.CookedValue -gt 0.5) {
      if ($c.InstanceName -match 'pid_(\d+)_.*engtype_(.+)$') {
        $p = $Matches[1]; $e = $Matches[2]
        if (-not $gpu.ContainsKey($p)) { $gpu[$p] = @{} }
        $gpu[$p][$e] = [math]::Round($c.CookedValue + [double]($gpu[$p][$e]), 2)
      }
    }
  }
  $named = @{}
  foreach ($p in $gpu.Keys) {
    $n = (Get-Process -Id ([int]$p)).ProcessName
    $named["$p" + ':' + "$n"] = $gpu[$p]
  }
  $o = [ordered]@{
    t = [math]::Round(([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()) / 1000.0, 2)
    cpu_pct = [math]::Round(($s.CounterSamples | ? { $_.Path -like '*\processor(_total)\% processor time' }).CookedValue, 2)
    cpu_perf_pct = [math]::Round(($s.CounterSamples | ? { $_.Path -like '*% processor performance' }).CookedValue, 2)
    avail_mb = ($s.CounterSamples | ? { $_.Path -like '*available mbytes' }).CookedValue
    gpu = $named
  }
  [Console]::Out.WriteLine(($o | ConvertTo-Json -Compress -Depth 4))
  [Console]::Out.Flush()
  Start-Sleep -Seconds 14
}
