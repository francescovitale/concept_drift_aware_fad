@echo off
set n_concepts=5
set n_features=16
set train_ratio=0.75
set n_nodes=3
set n_runs=5
set base_window=10000
set n_decimations=8
set variance=0.5

set base_out_dir=Output

echo Cleaning old generated data...
if exist "%base_out_dir%" (
    rmdir /s /q "%base_out_dir%"
)
mkdir "%base_out_dir%"

echo Starting dataset generation...
echo The Python script will automatically handle the downsampling (decimation)...
echo.

python data_generation.py ^
    --concepts %n_concepts% ^
    --features %n_features% ^
    --base_window %base_window% ^
    --num_decimations %n_decimations% ^
    --train_ratio %train_ratio% ^
    --nodes %n_nodes% ^
    --num_datasets %n_runs% ^
    --variance %variance% ^
    --out_dir "%base_out_dir%"

echo.
echo All dataset generations are complete!
pause