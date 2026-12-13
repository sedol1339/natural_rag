Хочу поделиться некоторыми прикольными штуками для Каскада, которые вроде простые, но до которых не сразу дошел

1. Добавьте в ~/.bashrc: export HOME=/userspace/$USER. Это автоматически установит домашнюю директорию в /userspace для HF, PIP, UV и прочего, что забивает директорию /home. То есть HF_HOME, например, уже не нужно будет прописывать. На всякий случай для фикса потенциальных проблем лучше сделать вдобавок: ln -s /home/$USER/.bashrc /userspace/$USER/.bashrc.

2. Алиас для печати статусов по нодам с GPU:

```
alias Q="
sinfo;
squeue --partition=a100,a800 -o '%.18i %.9P %.30j %.8u %.2t %.10M %.6D %R';
sacct -X --format=jobid%15,jobname%40,partition,nodelist%15,alloccpus,state%20,ExitCode,DerivedExitcode,Comment,elapsed;
"
```

Пара скриптов, которые позволяют запустить любой скрипт через slurm. Например:

`bash slurm.sh job_name python your_file.py`

Вместо python your_file.py может идти любая команда

# slurm_callee.sh

```
#!/bin/sh

# A script for Cascade SB RAS cluster
# This script will be called by slurm.sh on a computational node

#SBATCH --job-name=unnamed
#SBATCH --output=results/slurm_logs/unnamed.log
#SBATCH --error=results/slurm_logs/unnamed.log
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16

echo Will use conda env: $CONDA_DEFAULT_ENV

. "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate $CONDA_DEFAULT_ENV

echo Python interpreter path: "$(which python)"

export PATH=/usr/local/cuda-11/bin${PATH:+:${PATH}}
export HOME=/userspace/$USER
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

bash -c "$CMD"
```

-----

# slurm.sh

```
#!/bin/sh

# A script for Cascade SB RAS cluster
# A Slurm script that will run $CMD on the computational node

export JOB_NAME="$1"  # take the first argument
export CMD="${@:2}"  # take the second, third etc. arguments

export CONDA_DEFAULT_ENV
export _CONDA_ROOT

mkdir tmp/slurm_logs -p
LOG_FILE=tmp/slurm_logs/$JOB_NAME.log

echo JOB NAME: $JOB_NAME
echo CMD: $CMD
echo LOG FILE: $LOG_FILE

sbatch --job-name=$JOB_NAME --output=$LOG_FILE --error=$LOG_FILE scripts/slurm_callee.sh
```
