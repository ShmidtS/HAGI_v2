# Запуск рабочего цикла отвязанно от вызвавшей оболочки (переменные — по scripts/cycle_env.md).
# Start-Process создаёт независимый процесс; сценарий сразу выходит, ничего не ждёт.
# Второй экземпляр не запускается: два писателя в одну книгу портят её (проверка по командной строке процесса).
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*neuro_symbolic_cycle.py*' }
if ($running) { foreach ($p in $running) { Write-Output ("cycle already running: PID " + $p.ProcessId) }; exit 0 }
$env:OPENBLAS_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_MAIN_FREE = '1'
$env:HAGI_DEVICE = 'cuda'; $env:HAGI_ARCH = 'optimal'; $env:HAGI_TEXT_ONLY = '1'; $env:HAGI_SYMBOLIC = '1'
$env:PYTORCH_ROCM_ARCH = 'gfx1151'; $env:GC_PYTHON_THRESHOLD = '200'
# Журнал прошлого запуска сохраняется (новый процесс перезаписывает cycle.log).
# Пути журнала — только абсолютные: задача запускается из C:\Windows\System32, и относительный путь
# перенаправления там молча не создаёт файл (проверено 20.12: цикл шёл без журнала, monitor_cycle его не видел).
if (Test-Path 'C:\HAGI_v2\checkpoints\cycle.log') { Move-Item -Force 'C:\HAGI_v2\checkpoints\cycle.log' 'C:\HAGI_v2\checkpoints\cycle.prev.log' }
if (Test-Path 'C:\HAGI_v2\checkpoints\cycle_err.log') { Move-Item -Force 'C:\HAGI_v2\checkpoints\cycle_err.log' 'C:\HAGI_v2\checkpoints\cycle_err.prev.log' }
Start-Process python -ArgumentList '-X', 'utf8', 'scripts/neuro_symbolic_cycle.py' -WorkingDirectory C:\HAGI_v2 `
    -WindowStyle Hidden -RedirectStandardOutput C:\HAGI_v2\checkpoints\cycle.log -RedirectStandardError C:\HAGI_v2\checkpoints\cycle_err.log
