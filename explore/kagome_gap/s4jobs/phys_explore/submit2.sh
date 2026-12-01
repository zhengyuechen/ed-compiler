cd ${EDC_ROOT}/kagome_gap
for n in pD800_A pD800_N pD800_C pD800_F pD800_S pD1200_A pD1200_N pD1200_C pD1200_F pD1200_S pD2400_A pD2400_N pD2400_C pD2400_F pD2400_S; do sbatch --job-name=$n --time=01:00:00 --partition=general-gpu --cpus-per-task=4 --mem=128G --export=ALL,ENGINE=v3gy,CMD=${EDC_ROOT}/kagome_gap/code/phys/explore/$n.cmd code/s4.sbatch; done
