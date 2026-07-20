@echo off
cd /d E:\Github\QAC_Gap_Predictor
"C:\Users\41315\.conda\envs\gnn_env\python.exe" -u scripts\models\demo\legacy_optuna_pretrain.py --max-epochs 1000 --patience 50 --batch-size 64 --log-every 10 1>"models\demo\legacy_optuna_pretrain\training.live.log" 2>&1
