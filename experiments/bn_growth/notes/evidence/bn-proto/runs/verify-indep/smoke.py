import sys, torch, warnings
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, '.')
torch.set_default_dtype(torch.float64)
import vlib; vlib.banner()
for kind in ['linear', 'conv', 'fullconv']:
    for hidden in [0, 2]:
        for bias in [True, False]:
            x, y = vlib.block_data(kind, 0, 32)
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter('always')
                    b = vlib.prepare_block_growth(kind, 0, hidden, bias, None, x, y)
                    m = getattr(b.first_layer, '_extension_moments', 'NA')
                    b.set_scaling_factor(1.0); b.eval()
                    sc = vlib.mse(b.extended_forward(x), y)
                    b.apply_change(); b.delete_update(); b.eval()
                    inst = vlib.mse(b(x), y)
                print(kind, hidden, bias, 'k=', b.hidden_neurons, 'scored', sc, 'inst', inst, 'src', None if not isinstance(m, dict) else m['source'], [str(i.message)[:80] for i in w if 'GROMO' in str(i.message)])
            except Exception as e:
                import traceback; traceback.print_exc(); print(kind, hidden, bias, 'ERR', repr(e)[:200])
