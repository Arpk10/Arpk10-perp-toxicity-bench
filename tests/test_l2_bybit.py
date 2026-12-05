"""Unit tests for Bybit L2 snapshot + delta order book reconstruction."""

import json
import numpy as np
from src.l2_bybit import parse_bybit_ob_lines
from src.features import multi_level_ofi


def test_l2_snapshot_and_delta_reconstruction():
    msgs = [
        {
            "topic": "orderbook.200.BTCUSDT",
            "type": "snapshot",
            "ts": 1700000000100,
            "cts": 1700000000098,
            "data": {
                "b": [["95000.0", "2.5"], ["94999.5", "4.0"], ["94999.0", "6.0"]],
                "a": [["95000.5", "1.5"], ["95001.0", "3.0"], ["95001.5", "5.0"]],
            },
        },
        {
            "topic": "orderbook.200.BTCUSDT",
            "type": "delta",
            "ts": 1700000000200,
            "cts": 1700000000199,
            "data": {
                "b": [["95000.0", "0.0"], ["94999.5", "5.5"]],  # 95000.0 removed, 94999.5 becomes new best bid
                "a": [["95000.5", "2.5"]],                        # 95000.5 size increased by +1.0
            },
        },
    ]
    df = parse_bybit_ob_lines([json.dumps(m) for m in msgs], max_updates=10)
    assert df.height == 2
    assert df["bid_px_0"][0] == 95000.0 and df["bid_sz_0"][0] == 2.5
    assert df["bid_px_0"][1] == 94999.5 and df["bid_sz_0"][1] == 5.5
    assert df["bid_px_1"][1] == 94999.0 and df["bid_sz_1"][1] == 6.0
    assert df["ask_sz_0"][1] == 2.5

    ofi_1 = multi_level_ofi(df, 1)
    ofi_5 = multi_level_ofi(df, 5)
    assert ofi_1[1] != ofi_5[1]  # Multi-level OFI genuinely differs from L1 OFI
