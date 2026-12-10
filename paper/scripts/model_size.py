"""Parameter and multiply-accumulate (MAC) counts of the three models, computed analytically
(no torch needed). Matches floodseg/models/fusion.py with a ResNet-18 encoder, 256x256 input.

    python paper/scripts/model_size.py
"""
H = 256


def conv(cin, cout, k, hout, bias=False):
    p = cin * cout * k * k + (cout if bias else 0)
    return p, cin * cout * k * k * hout * hout


def bn(c):
    return 2 * c, 0


def resnet18(cin, h=H):
    P = M = 0
    def add(x):
        nonlocal P, M
        P += x[0]; M += x[1]
    s = h // 2
    add(conv(cin, 64, 7, s)); add(bn(64))
    s //= 2  # maxpool
    chans = [(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
    for cin_, cout, stride in chans:
        so = s // stride
        for b in range(2):
            st = stride if b == 0 else 1
            ci = cin_ if b == 0 else cout
            add(conv(ci, cout, 3, so)); add(bn(cout)); add(conv(cout, cout, 3, so)); add(bn(cout))
            if b == 0 and (st != 1 or ci != cout):
                add(conv(ci, cout, 1, so)); add(bn(cout))
        s = so
    return P, M


def resnet101(cin, h=H):
    """Bottleneck ResNet-101 (blocks 3, 4, 23, 3; expansion 4), torchvision layout (stride on the 3x3 conv)."""
    P = M = 0
    def add(x):
        nonlocal P, M
        P += x[0]; M += x[1]
    s = h // 2
    add(conv(cin, 64, 7, s)); add(bn(64))
    s //= 2
    inp = 64
    for width, blocks, stride in [(64, 3, 1), (128, 4, 2), (256, 23, 2), (512, 3, 2)]:
        out = width * 4
        for b in range(blocks):
            st = stride if b == 0 else 1
            so = s // st
            add(conv(inp, width, 1, s)); add(bn(width))
            add(conv(width, width, 3, so)); add(bn(width))
            add(conv(width, out, 1, so)); add(bn(out))
            if b == 0:
                add(conv(inp, out, 1, so)); add(bn(out))
            inp, s = out, so
    return P, M


def decoder(skips=(256, 128, 64, 64, 0), top=512):
    P = M = 0
    skips, dec, cin, res = list(skips), [256, 128, 64, 32, 16], top, H // 32
    for sk, co in zip(skips, dec):
        res *= 2
        for x in (conv(cin + sk, co, 3, res), bn(co), conv(co, co, 3, res), bn(co)):
            P += x[0]; M += x[1]
        cin = co
    hp, hm = conv(16, 3, 1, H, bias=True)
    return P + hp, M + hm


def gates(n_mod):
    P = M = 0
    for ch, res in [(64, H // 2), (64, H // 4), (128, H // 8), (256, H // 16), (512, H // 32)]:
        for x in [conv(ch, 1, 1, res, bias=True)] * n_mod + [conv(ch, ch, 1, res), bn(ch)]:
            P += x[0]; M += x[1]
    return P, M


def total(parts):
    return sum(p for p, _ in parts), sum(m for _, m in parts)


models = {
    "SAR-only (4 SAR + 2 flags)": total([resnet18(6), decoder()]),
    "Early fusion (17 bands + 4 flags)": total([resnet18(21), decoder()]),
    "Mid fusion (4 encoders: 2, 2, 10, 3 ch)": total([resnet18(2), resnet18(2), resnet18(10), resnet18(3), gates(4), decoder()]),
    # ablations (Dec 2026): the ungated variant keeps the gate convolutions' parameters but fixes their scores
    "Early fusion, ResNet-101 encoder": total([resnet101(21), decoder((1024, 512, 256, 64, 0), 2048)]),
}
if __name__ == "__main__":
    for k, (p, m) in models.items():
        print(f"{k:42s} params {p / 1e6:6.2f} M   MACs {m / 1e9:6.2f} G per 256x256 chip")
