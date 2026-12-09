#requires -Version 5.1
<#
  扫描本机所有 Python 解释器 / 虚拟环境，并探测关键科学计算包。
  只读操作，不修改任何环境。
#>
$ErrorActionPreference = 'SilentlyContinue'

function Write-Head($t) {
    Write-Output ""
    Write-Output ("=" * 78)
    Write-Output "  $t"
    Write-Output ("=" * 78)
}

$found = New-Object System.Collections.Generic.List[object]

function Add-Candidate([string]$path, [string]$source) {
    if (-not $path) { return }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return }
    $item = Get-Item -LiteralPath $path
    if ($item.Name -notmatch '^python(w)?\.exe$') { return }
    $full = $item.FullName
    foreach ($f in $found) { if ($f.Path -ieq $full) { $f.Sources += ", $source"; return } }
    $found.Add([pscustomobject]@{
        Path    = $full
        Sources = $source
    })
}

# ---------------------------------------------------------------- 1. 注册表
Write-Head "1. 注册表登记的 Python（权威安装列表）"
$regRoots = @(
    'HKLM:\SOFTWARE\Python\PythonCore',
    'HKLM:\SOFTWARE\WOW6432Node\Python\PythonCore',
    'HKCU:\SOFTWARE\Python\PythonCore'
)
$regHits = @()
foreach ($root in $regRoots) {
    if (-not (Test-Path $root)) { continue }
    foreach ($ver in Get-ChildItem $root) {
        $ip = Join-Path $ver.PSPath 'InstallPath'
        $v = Get-ItemProperty -Path $ip
        if ($v) {
            $exe = $v.'ExecutablePath'
            if (-not $exe) { $exe = Join-Path $v.'(default)' 'python.exe' }
            $regHits += [pscustomobject]@{ Hive = $root; Version = $ver.PSChildName; Path = $v.'(default)'; Executable = $exe }
            Add-Candidate $exe "registry $($ver.PSChildName)"
        }
    }
}
if ($regHits.Count -eq 0) { Write-Output "  (无可读注册表项，可能为免安装/便携版)" }
else { $regHits | Format-Table -AutoSize | Out-String -Width 200 | Write-Output }

# ---------------------------------------------------------------- 2. 启动器
Write-Head "2. py 启动器登记（py -0p）"
& py -0p 2>&1 | ForEach-Object {
    Write-Output "  $_"
    if ($_ -match '([A-Za-z]:\\.*python\.exe)') { Add-Candidate $matches[1] 'py-launcher' }
}

# ---------------------------------------------------------------- 3. PATH
Write-Head "3. PATH 上的 python / Scripts 目录"
$pathEntries = $env:PATH -split ';' | Where-Object { $_ }
$pathHits = $pathEntries | Where-Object { $_ -match 'python|Scripts|conda|uv' }
if ($pathHits) { $pathHits | ForEach-Object { Write-Output "  $_" } } else { Write-Output "  (无)" }
foreach ($p in $pathEntries) {
    if (-not $p) { continue }
    Add-Candidate (Join-Path $p 'python.exe') 'PATH'
    Add-Candidate (Join-Path $p 'python3.exe') 'PATH'
}

Write-Output ""
Write-Output "  where python:"
& where.exe python 2>&1 | ForEach-Object { Write-Output "    $_"; Add-Candidate $_ 'where-python' }
Write-Output "  where python3:"
& where.exe python3 2>&1 | ForEach-Object { Write-Output "    $_"; Add-Candidate $_ 'where-python3' }

# ---------------------------------------------------------------- 4. 常见目录
Write-Head "4. 常见安装目录"

$roots = @(
    "$env:LOCALAPPDATA\Programs\Python",
    "$env:USERPROFILE\anaconda3",
    "$env:USERPROFILE\miniconda3",
    "$env:USERPROFILE\miniforge3",
    "$env:USERPROFILE\mambaforge",
    "$env:LOCALAPPDATA\anaconda3",
    "$env:LOCALAPPDATA\miniconda3",
    "$env:LOCALAPPDATA\miniforge3",
    "C:\ProgramData\anaconda3",
    "C:\ProgramData\miniconda3",
    "C:\Program Files\Python*",
    "C:\Python*",
    "$env:USERPROFILE\AppData\Roaming\Python",
    "$env:USERPROFILE\.local\share\uv\python",
    "$env:APPDATA\uv\python",
    "$env:USERPROFILE\.pyenv\pyenv-win\versions",
    "D:\dev",
    "D:\01-工具链",
    "C:\dev"
)

foreach ($r in $roots) {
    $dirs = Get-Item -Path $r -ErrorAction SilentlyContinue
    if (-not $dirs) { continue }
    if ($dirs -isnot [array]) { $dirs = @($dirs) }
    foreach ($d in $dirs) {
        if ($d.PSIsContainer) { Add-Candidate (Join-Path $d.FullName 'python.exe') "dir $($d.FullName)" }
        $sub = Get-ChildItem -LiteralPath $d.FullName -Filter 'python.exe' -Recurse -Depth 3 -File -ErrorAction SilentlyContinue
        foreach ($s in $sub) { Add-Candidate $s.FullName "scan $($d.FullName)" }
    }
}

# ---------------------------------------------------------------- 5. 虚拟环境
Write-Head "5. 虚拟环境（venv / virtualenv / poetry / pipx / conda envs）"
$venvRoots = @(
    "$env:LOCALAPPDATA\pypoetry\Cache\virtualenvs",
    "$env:LOCALAPPDATA\pypoetry\Virtualenvs",
    "$env:USERPROFILE\.local\pipx\venvs",
    "$env:USERPROFILE\.virtualenvs",
    "$env:USERPROFILE\.conda\envs",
    "$env:USERPROFILE\anaconda3\envs",
    "$env:USERPROFILE\miniconda3\envs",
    "$env:LOCALAPPDATA\miniconda3\envs",
    "$env:USERPROFILE\.venv",
    "$env:USERPROFILE\venv",
    (Get-Location).Path
)
foreach ($r in $venvRoots) {
    if (-not (Test-Path -LiteralPath $r)) { continue }
    $hits = Get-ChildItem -LiteralPath $r -Filter 'python.exe' -Recurse -Depth 4 -File -ErrorAction SilentlyContinue
    foreach ($h in $hits) { Add-Candidate $h.FullName "venv $r" }
}

# ---------------------------------------------------------------- 6. 包管理器
Write-Head "6. 其它 Python 包管理器 / 版本管理器"
foreach ($tool in @('conda', 'mamba', 'uv', 'poetry', 'pipx', 'pyenv', 'python')) {
    $c = Get-Command $tool -ErrorAction SilentlyContinue
    if ($c) { Write-Output ("  {0,-8} -> {1}" -f $tool, $c.Source) }
    else { Write-Output ("  {0,-8} -> (未安装)" -f $tool) }
}

# ---------------------------------------------------------------- 探测
Write-Head "7. 逐个探测版本与关键包"

$probe = @'
import sys, json, os
mods = ["numpy","scipy","PIL","cv2","pywt","skimage","matplotlib","torch","pandas",
        "sklearn","numba","numba", "tifffile","imageio","h5py","openpyxl","python_docx","pptx"]
out = {"version": sys.version.split()[0],
       "executable": sys.executable,
       "prefix": sys.prefix,
       "base_prefix": getattr(sys, "base_prefix", sys.prefix),
       "is_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
       "bits": 64 if sys.maxsize > 2**32 else 32,
       "mods": {}}
for m in mods:
    try:
        mod = __import__(m)
        out["mods"][m] = getattr(mod, "__version__", "ok")
    except Exception:
        out["mods"][m] = None
print("@@JSON@@" + json.dumps(out))
'@

$rows = @()
$i = 0
foreach ($f in $found) {
    $i++
    Write-Output ""
    Write-Output ("--- [{0}/{1}] {2}" -f $i, $found.Count, $f.Path)
    Write-Output ("    来源: {0}" -f $f.Sources)
    $raw = & $f.Path -c $probe 2>&1
    $line = $raw | Where-Object { $_ -like '@@JSON@@*' } | Select-Object -First 1
    if (-not $line) {
        Write-Output "    !! 无法执行（可能是占位存根或损坏）: $($raw | Select-Object -First 1)"
        continue
    }
    $j = ($line -replace '^@@JSON@@', '') | ConvertFrom-Json
    $kind = if ($j.is_venv) { "venv" } else { "base" }
    Write-Output ("    Python {0}  {1}-bit  [{2}]" -f $j.version, $j.bits, $kind)
    Write-Output ("    prefix: {0}" -f $j.prefix)
    if ($j.is_venv) { Write-Output ("    base  : {0}" -f $j.base_prefix) }
    $present = $j.mods.PSObject.Properties | Where-Object { $_.Value } | ForEach-Object { "$($_.Name)=$($_.Value)" }
    $missing = $j.mods.PSObject.Properties | Where-Object { -not $_.Value } | ForEach-Object { $_.Name }
    Write-Output ("    有: {0}" -f (($present -join ', ')))
    if ($missing) { Write-Output ("    缺: {0}" -f (($missing -join ', '))) }
    $rows += [pscustomobject]@{
        Version = $j.version
        Bit     = $j.bits
        Kind    = $kind
        Prefix  = $j.prefix
        Path    = $f.Path
    }
}

Write-Head "8. 汇总"
Write-Output ("共发现 {0} 个可执行的 python.exe" -f $rows.Count)
$rows | Sort-Object Prefix -Unique | Format-Table -AutoSize -Wrap | Out-String -Width 220 | Write-Output
