# Windows runs Task Scheduler jobs as low-importance background work (below-normal priority +
# EcoQoS power throttling), which pins them to the E-cores of the i7-14700F. This watcher opts every
# main.py / launcher process out of throttling and sets Normal priority, once a minute, until the
# experiment launcher and all training/sweep processes are gone.
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class PT {
  [StructLayout(LayoutKind.Sequential)] public struct STATE { public uint Version; public uint ControlMask; public uint StateMask; }
  [DllImport("kernel32.dll", SetLastError=true)] public static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
  [DllImport("kernel32.dll", SetLastError=true)] public static extern bool SetProcessInformation(IntPtr h, int cls, ref STATE s, uint size);
  [DllImport("kernel32.dll")] public static extern bool CloseHandle(IntPtr h);
  public static int HighQoS(uint pid) {
    IntPtr h = OpenProcess(0x0200, false, pid);
    if (h == IntPtr.Zero) return Marshal.GetLastWin32Error();
    STATE s = new STATE(); s.Version = 1; s.ControlMask = 1 | 4; s.StateMask = 0;
    bool ok = SetProcessInformation(h, 4, ref s, (uint)Marshal.SizeOf(s));
    int err = ok ? 0 : Marshal.GetLastWin32Error(); CloseHandle(h); return err;
  }
}
'@
$done = @{}
$idle = 0
while ($idle -lt 5) {
    $procs = Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'main.py|analyze_sweep') -or
        ($_.Name -match 'bash.exe|cmd.exe' -and $_.CommandLine -match 'run_seeds|launch_seeds|run_rmio_seeds|launch_rmio_seeds|run_trust_sequence|launch_trust_sequence') }
    if ($procs) { $idle = 0 } else { $idle++ }
    foreach ($p in $procs) {
        if ($done.ContainsKey($p.ProcessId)) { continue }
        [void][PT]::HighQoS([uint32]$p.ProcessId)
        try { (Get-Process -Id $p.ProcessId -ErrorAction Stop).PriorityClass = 'Normal' } catch {}
        $done[$p.ProcessId] = $true
    }
    Start-Sleep -Seconds 60
}
