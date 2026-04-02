@echo off
set method=autoencoder gru 1dcnn
set dataset=no_dd dd dd_fl
set runs=run_1 run_2 run_3 run_4 run_5
set window_sizes=312 625 1250 2500 5000 10000

set data_source=Data

set temp_input=Input
set temp_output=Output

echo Cleaning Results folder...
if exist "Results" rmdir /s /q "Results"
mkdir "Results"

for %%w in (%window_sizes%) do (
    mkdir "Results\window_%%w"
    
    for %%r in (%runs%) do (
        mkdir "Results\window_%%w\%%r"
        
        for %%d in (%dataset%) do (
            mkdir "Results\window_%%w\%%r\%%d"
            
            for %%m in (%method%) do (
                echo.
                echo [RUNNING] Method: %%m ^| Scenario: %%d ^| Window: %%w ^| Run: %%r
                
                mkdir "Results\window_%%w\%%r\%%d\%%m"
                
                if exist "%temp_input%" rmdir /s /q "%temp_input%"
                mkdir "%temp_input%\%%d"
                xcopy /E /I /Y /Q "%data_source%\window_%%w\%%r\%%d" "%temp_input%\%%d" > nul
                
                if exist "%temp_output%" rmdir /s /q "%temp_output%"
                mkdir "%temp_output%"
                
                python %%m.py --scenario %%d --data_dir "%temp_input%" --window %%w --out_dir "%temp_output%"
                
                xcopy /E /I /Y /Q "%temp_output%" "Results\window_%%w\%%r\%%d\%%m\" > nul
            )
        )
    )
)

echo.
echo All Done!
pause