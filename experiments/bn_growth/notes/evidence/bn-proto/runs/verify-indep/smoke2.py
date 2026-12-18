import sys, json
sys.argv = ['x', sys.argv[1], '/dev/null', 'float64', 'none']
exec(open('check_containers.py').read().replace('if __name__ == "__main__":\n    main()', ''))
import time
for mn in ['resnet', 'resnet0', 'vgg']:
    t = time.time()
    r = grid_case(mn, 'default', VARIANTS[-1], 1.0)
    print(mn, round(time.time()-t, 2), {k: v for k, v in r.items() if not isinstance(v, list)})
