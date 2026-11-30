param(
    [ValidateSet('5070')]
    [string]$Gpu = '5070',
    [string]$Python = 'python'
)

& $Python -u EGNN/main_qm9_pairwise.py --gpu $Gpu --num_workers 0 --lr 5e-4 --property homo --exp_name has_128_64 --epochs 1000 --batch_size 128 --nf 128 --nf_sparse 64 --n_layers 10 --n_standard_layers 5 --n_pairwise_layers 5 --hybrid --pairwise_layer_type sym_asym
& $Python -u EGNN/main_qm9_pairwise.py --gpu $Gpu --num_workers 0 --lr 5e-4 --property homo --exp_name has_64_64 --epochs 1000 --batch_size 128 --nf 64 --nf_sparse 64 --n_layers 10 --n_standard_layers 5 --n_pairwise_layers 5 --hybrid --pairwise_layer_type sym_asym

& $Python -u EGNN/main_qm9_pairwise.py --gpu $Gpu --num_workers 0 --lr 5e-4 --property homo --exp_name has_128_64 --epochs 1000 --batch_size 128 --nf 128 --nf_sparse 64 --n_layers 10 --n_standard_layers 7 --n_pairwise_layers 5 --hybrid --pairwise_layer_type sym_asym
& $Python -u EGNN/main_qm9_pairwise.py --gpu $Gpu --num_workers 0 --lr 5e-4 --property homo --exp_name has_64_64 --epochs 1000 --batch_size 128 --nf 64 --nf_sparse 64 --n_layers 10 --n_standard_layers 7 --n_pairwise_layers 5 --hybrid --pairwise_layer_type sym_asym

& $Python -u EGNN/main_qm9_pairwise.py --gpu $Gpu --num_workers 0 --lr 5e-4 --property homo --exp_name has_128_64 --epochs 1000 --batch_size 128 --nf 128 --nf_sparse 64 --n_layers 10 --n_standard_layers 7 --n_pairwise_layers 3 --hybrid --pairwise_layer_type sym_asym
& $Python -u EGNN/main_qm9_pairwise.py --gpu $Gpu --num_workers 0 --lr 5e-4 --property homo --exp_name has_64_64 --epochs 1000 --batch_size 128 --nf 64 --nf_sparse 64 --n_layers 10 --n_standard_layers 7 --n_pairwise_layers 3 --hybrid --pairwise_layer_type sym_asym