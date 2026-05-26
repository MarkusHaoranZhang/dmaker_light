@echo off
REM Reproduce all figures and tables for the D-MAKER paper experiments.
REM Sections covered:
REM   5.1.1  Datasets             (synthetic, UCI gas, simulated UAV swarm)
REM   5.2    Preliminary studies  (Figure 1)
REM   5.3    Ablation             (Table 3)
REM   5.4    Comparative          (Table 4, Figure 5)
REM   5.5    Extended studies     (Figures 4, 6, 7 + Table 2 + dynamic+async)
REM
REM Run from the repo root (the dmaker_light folder containing this script):
REM     run_all.cmd
REM
REM Optional flags:
REM     --skip-train    : skip the ResNet-18 training (uses synthetic softmax)
REM     --skip-uci      : skip the UCI Gas Sensor dataset (no internet)
REM     --skip-uav-real : skip the real-ResNet-18 UAV experiment

setlocal
set PYTHONUNBUFFERED=1

set SKIP_TRAIN=0
set SKIP_UCI=0
set SKIP_UAV_REAL=0
set SKIP_GEOM=0
:parse_args
if "%~1"=="" goto args_done
if "%~1"=="--skip-train" set SKIP_TRAIN=1
if "%~1"=="--skip-uci" set SKIP_UCI=1
if "%~1"=="--skip-uav-real" set SKIP_UAV_REAL=1
if "%~1"=="--skip-geom" set SKIP_GEOM=1
shift
goto parse_args
:args_done

echo === [1/10] Sanity tests ===
python -m pytest dmaker_light\tests\test_core.py -v --tb=short
if errorlevel 1 goto :err

echo.
echo === [2/10] Synthetic 8-agent dataset (Table 4 row 1) ===
python -m dmaker_light.experiments.run_synthetic ^
    --output results/synthetic.csv
if errorlevel 1 goto :err

echo.
if %SKIP_UCI%==1 (
    echo === [3/10] UCI gas sensor SKIPPED ===
) else (
    echo === [3/10] UCI gas sensor dataset (Table 4 row 2; downloads ~70 MB) ===
    python -m dmaker_light.experiments.run_uci_gas ^
        --max-eval 1500 ^
        --output results/uci_gas.csv
)

echo.
echo === [4/10] UAV swarm with synthetic softmaxes (Table 4 row 3, fast) ===
python -m dmaker_light.experiments.dry_run ^
    --seeds 30 --targets 200 --difficulty 7.0 ^
    --output results/uav_swarm.csv
if errorlevel 1 goto :err

echo.
if %SKIP_TRAIN%==1 (
    echo === [5/10] Skip ResNet-18 training ^(--skip-train^) ===
) else (
    echo === [5/10] Train 6 ResNet-18 classifiers (10 epochs each, ^~30 min on GPU) ===
    python -m dmaker_light.train.train_resnet18 ^
        --epochs 10 --batch-size 256 ^
        --output checkpoints
)

echo.
if %SKIP_UAV_REAL%==1 (
    echo === [6/10] Skip real-ResNet-18 UAV experiment ===
) else (
    echo === [6/10] UAV swarm with real ResNet-18 inference (Table 4 row 3, paper-grade) ===
    python -m dmaker_light.experiments.run_uav_swarm ^
        --checkpoints checkpoints ^
        --data-root data/cifar ^
        --max-targets 200 --seeds 30 --test-noise 0.04 ^
        --output results/uav_swarm_real.csv
)

echo.
if %SKIP_GEOM%==1 (
    echo === [6b/10] Skip Stage B Lite geometric renderer experiment ===
) else (
    echo === [6b/10] UAV swarm with 3D geometric renders (Stage B Lite) ===
    python -m dmaker_light.experiments.run_uav_swarm_geometric ^
        --epochs 8 --train-targets 1200 --eval-targets 600 ^
        --seeds 30 --max-targets 200 --batch-size 128 --test-noise 0.06 ^
        --output results/uav_swarm_geometric.csv
    python -m dmaker_light.airsim_integration.geometric_renderer ^
        --out results/geometric_views_demo.png ^
        --n-targets 4 --image-size 96
)

echo.
echo === [7/10] Ablation study (Table 3) ===
python -m dmaker_light.experiments.run_ablation ^
    --seeds 10 --targets 100 ^
    --output results/ablation.csv
if errorlevel 1 goto :err

echo.
echo === [8/10] Render full Table 4 (LaTeX) + scatter figure ===
python -m dmaker_light.experiments.compose_table4
python -m dmaker_light.experiments.plot_results ^
    --input results/uav_swarm_real.csv ^
    --out-dir results 2> nul
if errorlevel 1 (
    python -m dmaker_light.experiments.plot_results ^
        --input results/uav_swarm.csv ^
        --out-dir results
)

echo.
echo === [9/10] Convergence + topology + sensitivity + mis-spec figures ===
python -m dmaker_light.experiments.plot_convergence ^
    --out-dir results
python -m dmaker_light.experiments.plot_convergence_rate ^
    --out-dir results
python -m dmaker_light.experiments.plot_sensitivity ^
    --seeds 5 --targets 100 ^
    --out-dir results
python -m dmaker_light.experiments.plot_misspec ^
    --out-dir results

echo.
echo === [10/10] Communication scalability + dynamic/async robustness ===
python -m dmaker_light.experiments.run_scalability ^
    --output results/scalability.csv
python -m dmaker_light.experiments.run_dynamic ^
    --max-iters 80 ^
    --out-dir results

echo.
echo === DONE ===
echo All results written under results\
exit /b 0

:err
echo.
echo *** Build step failed. Aborting. ***
exit /b 1
