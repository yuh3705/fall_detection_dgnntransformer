# Chạy một lệnh dài trên Windows mà không để máy ngủ (chỉ trong lúc lệnh chạy; không đổi cài đặt nguồn).
#   -PyEnv  môi trường Python: thư mục venv (mặc định .venv) hoặc env conda, vd D:\ANACONDA\envs\torchenv
# Ví dụ:
#   powershell -ExecutionPolicy Bypass -File scripts\run_nosleep.ps1 -PyEnv D:\ANACONDA\envs\torchenv `
#       -Log runs\x.log -Cmd "bash scripts/run_experiments.sh e1"
param([Parameter(Mandatory)][string]$Cmd, [Parameter(Mandatory)][string]$Log, [string]$PyEnv = ".venv")

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8   # đọc output UTF-8 của bash đúng dấu tiếng Việt

$root = (Resolve-Path $PyEnv).Path
if (Test-Path "$root\python.exe") {   # env conda: python.exe ở gốc, DLL ở Library\bin
    $env:PATH = "$root;$root\Library\bin;$root\Scripts;" + $env:PATH
} else {                              # venv: python.exe trong Scripts
    $env:PATH = "$root\Scripts;" + $env:PATH
}
& python -c "import sys, torch; print('python', sys.executable, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())" |
    Out-File -FilePath $Log -Encoding utf8

try {
    & "C:\Program Files\Git\bin\bash.exe" -c "$Cmd 2>&1 | grep --line-buffered -v -E '[0-9]+%\|'; echo exit `${PIPESTATUS[0]}" |
        Out-File -FilePath $Log -Encoding utf8 -Append
} finally {
    [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
