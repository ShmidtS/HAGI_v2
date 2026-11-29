# Запуск рабочего цикла отвязанно от вызвавшей оболочки (переменные — по scripts/cycle_env.md).
# Start-Process создаёт независимый процесс; сценарий сразу выходит, ничего не ждёт.
$env:OPENBLAS_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_MAIN_FREE = '1'
$env:HAGI_DEVICE = 'cuda'; $env:HAGI_ARCH = 'optimal'; $env:HAGI_TEXT_ONLY = '1'; $env:HAGI_SYMBOLIC = '1'
$env:PYTORCH_ROCM_ARCH = 'gfx1151'; $env:GC_PYTHON_THRESHOLD = '200'
Start-Process python -ArgumentList '-X', 'utf8', 'scripts/neuro_symbolic_cycle.py' -WorkingDirectory C:\HAGI_v2 `
    -WindowStyle Hidden -RedirectStandardOutput checkpoints\cycle.log -RedirectStandardError checkpoints\cycle_err.log
