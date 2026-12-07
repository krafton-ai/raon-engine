"""Replay accepted RDA steps with the rank updates computed during verification."""
from functools import lru_cache

import mlx.core as mx


_REPLAY = r"""
const uint lane = thread_position_in_threadgroup.x;
const uint head = thread_position_in_grid.z;
const uint key_head = head / (ValueHeads / KeyHeads);
const uint start_value = thread_position_in_grid.y * 2;
const uint first_key = lane * 4;
float4 state[2];
for (uint row = 0; row < 2; ++row) {
    const uint offset = (head * Values + start_value + row) * 128 + first_key;
    state[row] = reinterpret_cast<device const float4*>(initial)[offset / 4];
}
for (uint t = 0; t < Steps; ++t) {
    const uint ko = (t * KeyHeads + key_head) * 128 + first_key;
    const uint go = (t * ValueHeads + head) * 128 + first_key;
    const uint vo = (t * ValueHeads + head) * Values + start_value;
    const float4 k = float4(reinterpret_cast<device const vec<bfloat16_t, 4>*>(keys)[ko / 4]);
    const float4 g = reinterpret_cast<device const float4*>(decay)[go / 4];
    for (uint row = 0; row < 2; ++row) {
        const float4 decayed = state[row] * g;
        state[row] = fma(k, float4(delta[vo + row]), decayed);
    }
}
for (uint row = 0; row < 2; ++row) {
    const uint offset = (head * Values + start_value + row) * 128 + first_key;
    reinterpret_cast<device float4*>(out)[offset / 4] = state[row];
}
"""


@lru_cache(maxsize=1)
def _replay():
    return mx.fast.metal_kernel(
        name="raon_rda_replay_forward_delta",
        input_names=["keys", "decay", "delta", "initial"], output_names=["out"], source=_REPLAY,
    )


def replay_delta(k, g, delta, state, steps):
    _, _, key_heads, _ = k.shape
    value_heads, values = delta.shape[2:]
    return _replay()(
        inputs=[k, g, delta, state],
        template=[("Steps", steps), ("KeyHeads", key_heads), ("ValueHeads", value_heads), ("Values", values)],
        grid=(32, values // 2, value_heads), threadgroup=(32, 4, 1),
        output_shapes=[state.shape], output_dtypes=[state.dtype],
    )[0]


@lru_cache(maxsize=1)
def _validated():
    # Check all replay widths before replacing any of the original replay inputs.
    shape = (1, 5, 40, 128)
    k = mx.zeros(shape, dtype=mx.bfloat16)
    g = mx.ones(shape, dtype=mx.float32)
    delta = mx.zeros(shape, dtype=mx.float32)
    initial = mx.zeros((1, 40, 128, 128), dtype=mx.float32)
    for steps in range(1, 6):
        try:
            mx.eval(replay_delta(k, g, delta, initial, steps))
        except (RuntimeError, ValueError):
            return False
    return True


def use_delta_replay(generator, package):
    if (getattr(mx, "__version__", None) != "0.32.4" or mx.default_device() != mx.gpu
            or not package["_exact_enabled"]() or not _validated()):
        return False

    state = package["_STATE"]
    original = generator._rollback

    def rollback(cache, n, length, saved):
        if n == 0 or all(frame[0] is not None for frame in state.replays):
            return original(cache, n, length, saved)

        for c, frame, (signal, keep) in zip(generator._rda_caches(cache), state.replays, state.signals, strict=True):
            q, k, v, g, beta, initial = frame
            c.cache[0] = mx.contiguous(signal[:, n:n + keep])
            if q is None:
                c.cache[1] = replay_delta(k, g, v, initial, n)
            else:
                c.cache[1] = package["gated_delta_kernel"](
                    q[:, :n], k[:, :n], v[:, :n], g[:, :n], beta[:, :n], initial, None,
                )[1]
        for layer, c in zip(generator.layers, cache, strict=True):
            if not layer.is_linear:
                c.trim(length - n)

    generator._rollback = rollback
    return True
