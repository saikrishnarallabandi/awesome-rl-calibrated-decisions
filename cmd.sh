# cmd.sh -- the runner abstraction (Kaldi convention).
#
# In Kaldi, stage scripts submit their compute through $train_cmd and
# never care where it runs: "run.pl" on a single machine, "queue.pl" on
# an SGE/Slurm cluster. Swapping this one file moves the whole recipe
# from a laptop to a cluster.
#
# This recipe runs on one machine, so the runner is a thin local shim
# with the same calling convention:
#     $train_cmd LOGFILE CMD [ARGS...]
train_cmd="utils/run_local.sh"
decode_cmd="utils/run_local.sh"
