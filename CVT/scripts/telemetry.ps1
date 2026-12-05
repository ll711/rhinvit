$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $root 'benchmarks/gpu_telemetry.csv'
$done = Join-Path $root 'benchmarks/TELEMETRY_DONE'

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class CvtHostCounters {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GetSystemTimes(out long idle, out long kernel, out long user);
    [StructLayout(LayoutKind.Sequential)] public struct Memory {
        public uint length, load;
        public ulong totalPhysical, availablePhysical, totalPageFile, availablePageFile,
            totalVirtual, availableVirtual, availableExtendedVirtual;
    }
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GlobalMemoryStatusEx(ref Memory memory);
}
'@

$machine = Get-CimInstance -ClassName Win32_ComputerSystem
$cpu = Get-CimInstance -ClassName Win32_Processor
$os = Get-CimInstance -ClassName Win32_OperatingSystem
$fields = 'name,driver_version,memory.total'
$gpu = & nvidia-smi.exe "--query-gpu=$fields" --format=csv,noheader,nounits
@{
    cpu = $cpu.Name
    physical_cores = $cpu.NumberOfCores
    logical_processors = $cpu.NumberOfLogicalProcessors
    installed_ram_bytes = $machine.TotalPhysicalMemory
    windows_version = $os.Version
    windows_name = $os.Caption
    gpu_name_driver_vram_mib = $gpu
    sampled_by = 'Windows nvidia-smi + kernel32 GetSystemTimes and GlobalMemoryStatusEx'
} | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $root 'benchmarks/host_environment.json')

$fields = 'temperature.gpu,power.draw,utilization.gpu,utilization.memory,memory.used,clocks.current.sm,clocks.current.memory,pstate'
$writer = [System.IO.StreamWriter]::new($destination, $true, [System.Text.UTF8Encoding]::new($false))
$writer.AutoFlush = $true
if ((Get-Item -LiteralPath $destination).Length -eq 0) {
    $writer.WriteLine('timestamp_unix_s,gpu_temp_c,gpu_power_w,gpu_util_pct,gpu_memory_util_pct,gpu_vram_used_mib,gpu_sm_mhz,gpu_memory_mhz,pstate,host_cpu_util_pct,host_ram_used_mib,host_ram_total_mib')
}
$culture = [Globalization.CultureInfo]::InvariantCulture
$prior = $null
try {
    while (-not (Test-Path -LiteralPath $done)) {
        $sample = (& nvidia-smi.exe "--query-gpu=$fields" --format=csv,noheader,nounits -i 0) -split ',' | ForEach-Object { $_.Trim() }
        [long]$idle = 0; [long]$kernel = 0; [long]$userTime = 0
        $status = [CvtHostCounters]::GetSystemTimes([ref]$idle, [ref]$kernel, [ref]$userTime)
        $cpuUse = ''
        $total = $kernel + $userTime
        if ($status -and $null -ne $prior -and $total -gt $prior.Total) {
            $cpuUse = (100.0 * (1.0 - ($idle - $prior.Idle) / ($total - $prior.Total))).ToString('F2', $culture)
        }
        if ($status) { $prior = @{Idle = $idle; Total = $total} }
        $mem = [CvtHostCounters+Memory]::new()
        $mem.length = [Runtime.InteropServices.Marshal]::SizeOf($mem)
        $used = ''; $installed = ''
        if ([CvtHostCounters]::GlobalMemoryStatusEx([ref]$mem)) {
            $used = (($mem.totalPhysical - $mem.availablePhysical) / 1MB).ToString('F2', $culture)
            $installed = ($mem.totalPhysical / 1MB).ToString('F2', $culture)
        }
        $time = ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0).ToString('F3', $culture)
        if ($sample.Count -eq 8) { $writer.WriteLine((@($time) + $sample + @($cpuUse, $used, $installed)) -join ',') }
        Start-Sleep -Milliseconds 900
    }
} finally {
    $writer.Dispose()
}
