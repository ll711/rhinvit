$root = Split-Path -Parent $PSScriptRoot
$file = Join-Path $root 'benchmarks/thermal_reasons.csv'
$done = Join-Path $root 'benchmarks/TELEMETRY_DONE'
$culture = [Globalization.CultureInfo]::InvariantCulture
$fields = 'clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap'
$writer = [System.IO.StreamWriter]::new($file, $true, [System.Text.UTF8Encoding]::new($false))
$writer.AutoFlush = $true
if ((Get-Item -LiteralPath $file).Length -eq 0) {
    $writer.WriteLine('timestamp_unix_s,gpu_hw_thermal_slowdown,gpu_sw_thermal_slowdown,gpu_sw_power_cap')
}
try {
    while (-not (Test-Path -LiteralPath $done)) {
        $r = (& nvidia-smi.exe "--query-gpu=$fields" --format=csv,noheader,nounits -i 0) -split ',' | ForEach-Object { $_.Trim() }
        $now = ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()/1000.0).ToString('F3',$culture)
        if ($r.Count -eq 3) { $writer.WriteLine((@($now)+$r) -join ',') }
        Start-Sleep -Milliseconds 950
    }
} finally {
    $writer.Dispose()
}
