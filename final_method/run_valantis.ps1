# Valantis's share of the experiments (config.SPLIT: B, D, F, H, I), on the laptop, every stage one after the other.
# Run in PowerShell from final_method\ :   .\run_valantis.ps1
# (if scripts are blocked:  powershell -ExecutionPolicy Bypass -File .\run_valantis.ps1)
# The existing work folder is reused: the LV month, the MV configurations and the Far West power flows that are
# already there are not computed again. Everything new goes to fm_* folders and final_method\ inside it.
$env:CM_WORK      = "C:\Users\balt5\Downloads\enertef_final\combined_method\work"
$env:ACTIVSG_DATA = "C:\Users\balt5\Downloads\enertef_final\combined_method\far_west\data"
$env:FM_WORKERS   = "4"          # cores per job
python run.py local --only valantis --workers 4
if ($LASTEXITCODE -eq 0) { Write-Host "done: tables in $env:CM_WORK\final_method\tables\tables.md" }
