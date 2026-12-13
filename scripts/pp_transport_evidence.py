"""Host-side contracts for isolated PP transport measurements."""
from math import isfinite
from statistics import median

# Four-arm Williams order. Across four repeats, each arm occupies each
# position once and each directed adjacent-arm pair occurs once.
ARMS = ('stock-normal', 'static-normal', 'stock-packed', 'static-packed')
_ORDER = (0, 1, 3, 2)


def arm_order(repeat):
    if type(repeat) is not int or repeat < 0:
        raise ValueError('invalid repeat')
    return tuple(ARMS[(i + repeat) % 4] for i in _ORDER)


def wire_schema(rows, hidden, residual_blocks, aux_count, tp, odd=False):
    """Model the existing flattened TP split and 16-byte packet alignment."""
    if any(type(x) is not int or x < 1 for x in (rows, hidden, residual_blocks, tp)) or type(aux_count) is not int or aux_count < 0:
        raise ValueError('invalid PP shape')
    fields = [('hidden_states', rows * hidden, 2),
              ('residual', rows * residual_blocks * hidden, 2)]
    fields += [(f'aux_hidden_states_{i}', rows * hidden, 2) for i in range(aux_count)]
    if odd:
        fields.append(('odd', rows * 3, 4))
    result = []
    packet = 0
    for key, n, itemsize in sorted(fields):
        split = tp > 1 and n % tp == 0
        wire = n * itemsize // tp if split else n * itemsize
        result.append(dict(key=key, full_bytes=n*itemsize, wire_bytes=wire,
                           split=split, packet_offset=packet))
        packet = (packet + wire + 15) // 16 * 16
    return dict(fields=result, direct_wire_bytes_per_lane=sum(x['wire_bytes'] for x in result),
                packed_wire_bytes_per_lane=packet,
                direct_p2p_calls=len(result), direct_tp_gathers=sum(x['split'] for x in result),
                packed_p2p_calls=1, packed_tp_gathers=int(any(x['split'] for x in result)),
                receiver_copy_bytes_stock=sum(x['full_bytes'] for x in result),
                status='SOURCE_MODEL_NOT_MEASURED')


def summarize_roundtrips(records, repeats, world):
    """Keep paired trials and the per-rank maxima; no cross-rank sum."""
    if type(repeats) is not int or repeats < 1 or type(world) is not int or world < 1:
        raise ValueError('invalid repeat/world')
    if len(records) != repeats * len(ARMS):
        raise ValueError('incomplete factorial trials')
    pairs = []
    for r in range(repeats):
        group = records[r*4:(r+1)*4]
        if tuple(x['arm'] for x in group) != arm_order(r) or any(x['repeat'] != r for x in group):
            raise ValueError('unexpected trial order')
        values = {}
        for x in group:
            lanes = x['rank_ms']
            if len(lanes) != world or not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in lanes):
                raise ValueError('invalid/missing rank timing')
            values[x['arm']] = max(lanes)
        sn, tn, sp, tp = (values[k] for k in ARMS)
        pairs.append(dict(repeat=r, max_rank_ms=values,
                          transport_delta_normal_ms=tn-sn,
                          transport_delta_packed_ms=tp-sp,
                          broadcast_delta_stock_ms=sp-sn,
                          broadcast_delta_static_ms=tp-tn,
                          interaction_ms=(tp-tn)-(sp-sn)))
    metrics = ('transport_delta_normal_ms', 'transport_delta_packed_ms',
               'broadcast_delta_stock_ms', 'broadcast_delta_static_ms', 'interaction_ms')
    return dict(status='SYNTHETIC_SERIAL_ROUNDTRIP_ONLY', repeats=repeats,
                trials=records, paired=pairs,
                median_max_rank_ms={k:median(p['max_rank_ms'][k] for p in pairs) for k in ARMS},
                median_paired_delta_ms={k:median(p[k] for p in pairs) for k in metrics})


def topology_groups(pp, tp=8):
    if type(pp) is not int or pp not in (3, 4) or tp != 8:
        raise ValueError('require TP8 PP3/4')
    nodes = [tuple(range(n*tp,(n+1)*tp)) for n in range(pp)]
    edges = [[(n*tp+l,(n+1)*tp+l) for l in range(tp)] for n in range(pp-1)]
    return nodes, edges
