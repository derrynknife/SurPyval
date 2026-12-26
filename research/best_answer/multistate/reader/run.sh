cd ${ROOT:?}/ms; export OMP_NUM_THREADS=1
for lo in 0 12 24 36 48; do for w in cr panel ppanel; do echo ms $w $lo; done; done > jobs; echo dev ppanel 36 >> jobs; echo dev ppanel 48 >> jobs
xargs -P 3 -L 1 sh -c 'PYTHONPATH=${ROOT:?}/br/$0 timeout 3000 ${ROOT:?}/v13/bin/python bat.py $1 $2 $(($2+12)) > r.$1.$0.$2 2>&1' < jobs
echo done
