#!/usr/bin/env python3
"""Walk-forward validation of ATR floor: optimize on 2023, test on 2024-2026."""
import subprocess
import pandas as pd
import numpy as np

def run_backtest(start, end, atr_floor, atr_floor_mode="dollar", no_ml=True, out=None):
    """Run backtest and return metrics."""
    cmd = [
        "python", "goldmine_standalone.py", "backtest",
        "--from", start, "--to", end,
        "--atr-floor", str(atr_floor),
        "--atr-floor-mode", atr_floor_mode,
        "--no-update"
    ]
    if no_ml:
        cmd.append("--no-ml")
    if out:
        cmd.extend(["--out", out])

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
    output = result.stdout

    # Parse output
    metrics = {}
    for line in output.split('\n'):
        if line.strip().startswith('trades ') and '|' in line and 'net' in line:
            parts = line.split('|')
            metrics['trades'] = int(parts[0].split()[1])
            metrics['net'] = float(parts[1].split('$')[1].replace(',', ''))
            metrics['per_trade'] = float(parts[2].split('$')[1])
            metrics['win'] = float(parts[3].split()[1].strip('%')) / 100
        if 'max closed-trade drawdown' in line:
            metrics['max_dd'] = float(line.split('$')[1].split()[0].replace(',', ''))
        if 'loss-limit exits' in line and '|' in line:
            parts = line.split('|')
            metrics['loss_limits'] = int(parts[0].split()[2])
            metrics['time_stops'] = int(parts[1].split()[2])
            metrics['targets'] = int(parts[2].split()[1])

    return metrics

# Test different floor values on 2023
print("=== OPTIMIZING ON 2023 ===")
floors = [2, 3, 4, 5, 6]
best_floor = None
best_net = -np.inf

for floor in floors:
    m = run_backtest("2023-01-01", "2024-01-01", floor, out=f"wf_2023_floor{floor}.csv")
    print(f"Floor ${floor}: trades={m.get('trades')}, net=${m.get('net'):,.0f}, per_trade=${m.get('per_trade'):.2f}, win={m.get('win'):.1%}, maxDD=${m.get('max_dd'):,.0f}")
    if m.get('net', -np.inf) > best_net:
        best_net = m['net']
        best_floor = floor

print(f"\nBest floor on 2023: ${best_floor} (net=${best_net:,.0f})")

# Apply best floor to 2024, 2025, 2026
print(f"\n=== WALK-FORWARD: APPLYING FLOOR ${best_floor} TO 2024-2026 ===")
total_gain = 0
for year in [2024, 2025, 2026]:
    m_floor = run_backtest(f"{year}-01-01", f"{year+1}-01-01", best_floor, out=f"wf_{year}_floor{best_floor}.csv")
    m_none = run_backtest(f"{year}-01-01", f"{year+1}-01-01", 0, out=f"wf_{year}_nofloor.csv")
    gain = m_floor.get('net', 0) - m_none.get('net', 0)
    total_gain += gain
    print(f"{year}: floor net=${m_floor.get('net',0):,.0f}, no-floor net=${m_none.get('net',0):,.0f}, gain=${gain:,.0f}")

print(f"\nTotal walk-forward gain 2024-2026: ${total_gain:,.0f}")

# Also test fixed $4 floor on all years (as in research)
print(f"\n=== FIXED $4 FLOOR ON ALL YEARS ===")
total_net_floor4 = 0
total_net_none = 0
for year in [2023, 2024, 2025, 2026]:
    m_floor = run_backtest(f"{year}-01-01", f"{year+1}-01-01", 4, out=f"fixed4_{year}.csv")
    m_none = run_backtest(f"{year}-01-01", f"{year+1}-01-01", 0, out=f"nofloor_{year}.csv")
    total_net_floor4 += m_floor.get('net', 0)
    total_net_none += m_none.get('net', 0)
    print(f"{year}: floor4=${m_floor.get('net',0):,.0f}, none=${m_none.get('net',0):,.0f}, diff=${m_floor.get('net',0)-m_none.get('net',0):,.0f}")

print(f"\nTotal 2023-2026: floor4=${total_net_floor4:,.0f}, none=${total_net_none:,.0f}, diff=${total_net_floor4-total_net_none:,.0f}")