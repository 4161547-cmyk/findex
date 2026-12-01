# Re-runs every benchmark of Labs 1-8 on this machine and packs the results.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#
# Takes ~30-40 minutes. Close the browser and other heavy programs; keep the laptop plugged in.
# Output: results\*.md / *.txt and findex-results.zip on the Desktop.

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
Set-Location (Split-Path -Parent $PSScriptRoot)
$start = Get-Date

function Step($text) { Write-Host "`n=== $text  ($([int]((Get-Date) - $start).TotalMinutes) min) ===" -ForegroundColor Cyan }
function Save($name, [scriptblock]$cmd) { & $cmd | Out-File -Encoding utf8 "results\$name" }

Step "1/9 tools"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$HOME\.local\bin;" + $env:Path
}
if (-not (Get-Command oha -ErrorAction SilentlyContinue)) {
    winget install --id hatoo.oha -e --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}
uv sync
New-Item -ItemType Directory -Force results | Out-Null
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors | Format-List | Out-File -Encoding utf8 results\machine.txt
Get-CimInstance Win32_ComputerSystem | Select-Object @{n = "RAM_GB"; e = { [math]::Round($_.TotalPhysicalMemory / 1GB) } } | Format-List | Out-File -Encoding utf8 -Append results\machine.txt
uv run python -c "import platform, sys; print(platform.platform(), sys.version)" | Out-File -Encoding utf8 -Append results\machine.txt

Step "2/9 corpus and index"
if (-not (Test-Path data\cpython)) { uv run python scripts/fetch_corpus.py --out data }
uv run findex index data -o index.bin

Step "3/9 Lab 1"
Save lab01.md { uv run python scripts/bench_lab01.py data --limits 500 0 }

Step "4/9 Lab 2"
Save lab02.md { uv run python scripts/bench_lab02.py data }

Step "5/9 Lab 3"
Save lab03_sanity.txt { uv run python scripts/sanity_lab03.py index.bin }
Save lab03_eval.md { uv run python scripts/eval_lab03.py index.bin }

Step "6/9 Lab 5 (GIL, then free-threaded 3.13t)"
Save lab05_gil.md { uv run python scripts/bench_lab05.py data --runs 3 --out docs/lab05_gil.json }
uv python install 3.13t
if (-not (Test-Path .venv-ft)) { uv venv .venv-ft --python 3.13t }
uv pip install -p .venv-ft --no-deps -e .
uv pip install -p .venv-ft numpy
uv pip install -p .venv-ft psutil   # optional: if it fails, the benchmark asks Windows directly
$ft = ".venv-ft\Scripts\python.exe"
& $ft -c "import sys; print('free-threaded, sys._is_gil_enabled() =', sys._is_gil_enabled())" | Out-File -Encoding utf8 results\lab05_ft_check.txt
$baseline = uv run python -c "import json; print(json.load(open('docs/lab05_gil.json'))['baseline'])"
Save lab05_ft.md { uv run python scripts/bench_lab05.py data --runs 3 --python $ft --executors serial threads --suffix " (3.13t)" --baseline $baseline --out docs/lab05_ft.json }
uv run python scripts/plot_lab05.py docs/lab05_gil.json docs/lab05_ft.json -o docs/lab05_speedup.png
Copy-Item docs\lab05_gil.json, docs\lab05_ft.json, docs\lab05_speedup.png results\
Save lab05_race_gil.txt { uv run python scripts/race_lab05.py }
Save lab05_race_ft.txt { & $ft scripts/race_lab05.py }
Save lab05_io.md { uv run python scripts/io_lab05.py }

Step "7/9 Lab 6"
Save lab06.md { uv run python scripts/bench_lab06.py data --max-pages 300 }
Save lab06_blocking.txt { uv run python scripts/blocking_lab06.py data }

Step "8/9 Lab 7 (local def/async/4 workers, oha local and on Render)"
Save lab07.md { uv run python scripts/bench_lab07.py index.bin }
if (Get-Command oha -ErrorAction SilentlyContinue) {
    $env:CACHE_SIZE = "0"
    $server = Start-Process -PassThru -WindowStyle Hidden -FilePath ".venv\Scripts\findex.exe" -ArgumentList "serve", "--index", "index.bin", "--port", "8400"
    Start-Sleep -Seconds 8
    Save lab07_oha_local.txt { oha -z 15s -c 50 --no-tui "http://127.0.0.1:8400/search?q=asyncio+event+loop" }
    Stop-Process -Id $server.Id -Force
    Remove-Item Env:\CACHE_SIZE
    Invoke-WebRequest -UseBasicParsing "https://findex-4k2t.onrender.com/health" -TimeoutSec 120 | Out-Null   # wake the free instance
    Save lab07_oha_deployed.txt { oha -z 30s -c 20 --no-tui "https://findex-4k2t.onrender.com/search?q=asyncio+event+loop" }
} else {
    "oha not installed" | Out-File -Encoding utf8 results\lab07_oha_missing.txt
}

Step "9/9 Lab 8"
Save lab08.md { uv run python scripts/bench_lab08.py index.bin }

Compress-Archive -Force -Path results\* -DestinationPath "$HOME\Desktop\findex-results.zip"
Write-Host "`nDONE in $([int]((Get-Date) - $start).TotalMinutes) min -> $HOME\Desktop\findex-results.zip" -ForegroundColor Green
