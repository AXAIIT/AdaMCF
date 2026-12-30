"""THOP-compatible Option A resource profile."""


def profile(w):
    f = p = 0
    prev = w[27]
    data = {}
    for i, h in enumerate([32, 16, 8]):
        out = w[27 + i]
        hidden = w[i * 9 : i * 9 + 9]
        kernel = 27 * prev if i == 0 else 0
        bn = prev if i == 0 else 0
        for u in hidden:
            kernel += 9 * (prev + out) * u
            bn += u + out
            prev = out
        params = kernel + 2 * bn
        flops = (2 * kernel + 8 * bn) * h * h
        data.update(
            {
                f"width{i + 1}": sum(hidden),
                f"output{i + 1}": out,
                f"F{i + 1}": flops,
                f"P{i + 1}": params,
            }
        )
        f += flops
        p += params
    data.update(flops=f + 20 * prev, params=p + 10 * prev + 10)
    return data
